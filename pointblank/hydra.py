from __future__ import annotations

import difflib
import inspect
import os
import re
import warnings
from collections.abc import Iterable, Mapping
from functools import cache
from importlib import import_module, resources
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

import yaml

from pointblank.contract import Step
from pointblank.steps import Steps
from pointblank.validate import Validate
from pointblank.yaml import (
    _STEP_BUNDLES,
    YAMLValidationError,
    YAMLValidator,
    _ablation_from_config,
    _bundle_function,
)

if TYPE_CHECKING:
    from pointblank.ablation import Ablation

__all__ = ["hydra_ablation", "hydra_compose", "hydra_interrogate", "hydra_steps", "hydra_validate"]

_BACKEND_ENV_VAR = "POINTBLANK_CONFIG_BACKEND"

# The config tree that ships with Pointblank; `pointblank.yaml` in it is the primary config
_CONF_DIR = Path(__file__).parent / "conf"

# The config group a user's file is stored in so that it can be selected into the base config
_FILE_GROUP = "pointblank/validation"

# The config group of check collections
_CHECKS_GROUP = "pointblank/checks"


@cache
def _backend() -> ModuleType:
    """Import the package that does the composing: `hydra` if it's installed, otherwise `lerna`.

    The two have the same API. Setting the `POINTBLANK_CONFIG_BACKEND` environment variable to
    `lerna` uses `lerna` even when `hydra` is installed.
    """
    requested = os.environ.get(_BACKEND_ENV_VAR, "").strip().lower()
    names = ("lerna",) if requested == "lerna" else ("hydra", "lerna")
    for name in names:
        try:
            return import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name:
                raise
    raise ImportError(
        "Composing a configuration requires `hydra-core` or `lerna`. "
        "Install them with `pip install pointblank[hydra]`."
    )


def _takes_version_base(backend: ModuleType) -> bool:
    """Whether `version_base=` should be given when a composition is started.

    `hydra` and `lerna` before 2.2 warn when it's left out, and later versions of `lerna` warn
    when it's given.
    """
    if backend.__name__ == "hydra":
        return True
    major, minor = (int(part) for part in backend.__version__.split(".")[:2])
    return (major, minor) < (2, 2)


def _quoted(value: Any) -> str:
    """Quote a value for use in an override, so that spaces and dots in it are kept as they are."""
    text = str(value).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{text}'"


def _check_built_in_names(search_path: list[Path]) -> None:
    """Refuse an option that's named like a built-in one, which would be used in its place."""
    for built_in in (_CONF_DIR / "pointblank").rglob("*.yaml"):
        option = built_in.relative_to(_CONF_DIR)
        for directory in search_path:
            if (directory / option).exists():
                raise YAMLValidationError(
                    f"'{directory / option}' has the name of an option that's built into "
                    f"Pointblank ('{option.with_suffix('').as_posix()}'), which would be used "
                    "in its place. Give the file a different name."
                )


def _check_collection_packages(defaults: Iterable[Any]) -> None:
    """Refuse check collections that aren't each under a key of their own in `checks`.

    Two collections with the same `# @package` header are merged into one, where the steps of
    the second replace those of the first.
    """
    selected: dict[str, str] = {}
    for default in defaults:
        path = default.config_path or ""
        if not path.startswith(f"{_CHECKS_GROUP}/"):
            continue
        package = default.package or ""
        if not package.startswith("checks."):
            raise YAMLValidationError(
                f"The check collection '{path}' must start with a `# @package checks.<name>` "
                "header, with a name that no other collection has."
            )
        if package in selected:
            raise YAMLValidationError(
                f"The check collections '{selected[package]}' and '{path}' are both packaged "
                f"as '{package}', so the steps of the first would be replaced by those of the "
                "second. Give each a different name in its `# @package` header."
            )
        selected[package] = path


@cache
def _groups() -> tuple[str, ...]:
    """The config groups that the base config has an entry for (e.g., `pointblank/thresholds`)."""
    defaults = yaml.safe_load((_CONF_DIR / "pointblank.yaml").read_text(encoding="utf-8"))[
        "defaults"
    ]
    return tuple(name for entry in defaults if isinstance(entry, dict) for name in entry)


def _unknown_group_error(group: str) -> YAMLValidationError:
    """An error for a `pointblank/...` group that doesn't exist, with the likely intended one."""
    groups = _groups()
    # Compare the names without the `pointblank/` that they all start with
    names = {name.removeprefix("pointblank/"): name for name in groups}
    close = difflib.get_close_matches(group.removeprefix("pointblank/"), names, n=1)
    suggestion = f" Did you mean `{names[close[0]]}`?" if close else ""
    listed = ", ".join(f"`{name}`" for name in groups)
    return YAMLValidationError(
        f"`{group}` isn't one of Pointblank's config groups.{suggestion} The groups are {listed}."
    )


def _unknown_group_in(message: str) -> str | None:
    """The `pointblank/...` group that a composition error is about, if it's not a known group.

    Hydra reports a misspelled group as a key that can't be overridden or deleted (and suggests
    adding a `+`, which wouldn't help). From lerna 2.3, an `override` of one in a defaults list is
    reported as having no earlier default to override.
    """
    match = re.search(
        r"(?:Could not (?:override|delete)[^']*|No earlier Group Default for )"
        r"'(pointblank/[^'/@]+)",
        message,
    )
    if match is None or match.group(1) in _groups():
        return None
    return match.group(1)


def _group_without_options_in(message: str) -> str | None:
    """The known group that a composition error is about, when it has no options to select.

    An override that selects an option of a group with none on the search path (such as
    `pointblank/checks`, without a `config_dir=`) is reported by Hydra as a key that can't be
    overridden (with the suggestion to add a `+`, which wouldn't help).
    """
    match = re.search(r"Could not override '(pointblank/[^'/@]+)'", message)
    if match is None or match.group(1) not in _groups():
        return None
    return match.group(1)


def _no_option_error(group: str, overrides: Iterable[str]) -> YAMLValidationError:
    """An error for an override that selects an option of a group that has no options."""
    selected = [
        override.split("=", 1)[1].replace("'", "").strip("[]")
        for override in overrides
        if override.lstrip("+~").split("=", 1)[0] == group and "=" in override
    ]
    option = f" named {selected[0]}" if selected else ""
    return YAMLValidationError(
        f"No option of `{group}`{option} was found. The options of a group are the YAML files "
        f"in a `{group}/` directory, which is looked up in the directory of the config file and "
        "in `config_dir=`."
    )


def _non_string_key(value: Any) -> tuple[bool, Any]:
    """Find a mapping key that isn't a string, anywhere in a value read from YAML."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                return True, key
            found = _non_string_key(item)
            if found[0]:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _non_string_key(item)
            if found[0]:
                return found
    return False, None


def _option_text(sources: list[Any], search_path: list[Path], config_path: str) -> str | None:
    """Read the file of an option from the first place that `lerna` finds it.

    That's one of the config sources of `lerna` itself (Pointblank's built-in options and the
    config trees of installed packages), or else one of the directories of the search path.
    """
    name = f"{config_path}.yaml"
    for source in sources:
        if source.scheme() not in ("file", "pkg") or not source.is_config(config_path):
            continue
        if source.scheme() == "file":
            return (Path(source.path) / name).read_text(encoding="utf-8")
        return resources.files(source.path).joinpath(name).read_text(encoding="utf-8")
    for directory in search_path:
        if (directory / name).is_file():
            return (directory / name).read_text(encoding="utf-8")
    return None


def _check_lerna_keys(sources: list[Any], search_path: list[Path], defaults: Iterable[Any]) -> None:
    """Refuse an option file with mapping keys that aren't strings, when composing with `lerna`.

    `lerna` reads the files of options with a YAML parser that drops these keys (such as the
    numeric codes of a missing-value spec) without an error. The config file itself is read with
    OmegaConf, which keeps them.
    """
    for default in defaults:
        path = default.config_path or ""
        if not path.startswith("pointblank/") or path.startswith(f"{_FILE_GROUP}/"):
            continue
        text = _option_text(sources, search_path, path)
        if text is None:
            continue
        try:
            found, key = _non_string_key(yaml.safe_load(text))
        except yaml.YAMLError:
            continue
        if found:
            raise YAMLValidationError(
                f"The option '{path}' has a mapping key that isn't a string ({key!r}), which "
                "`lerna` drops when it reads the file of an option. Write these values in the "
                "configuration file itself, where they're kept, or compose with `hydra-core` "
                f"(which is used when it's installed, unless `{_BACKEND_ENV_VAR}` is set to "
                "`lerna`)."
            )


def _collections(config: dict) -> dict[str, list[Any]]:
    """Take the check collections out of a composed config, as the list of steps of each."""
    collections = {}
    for name, collection in (config.pop("checks", None) or {}).items():
        if not isinstance(collection, dict) or not isinstance(collection.get("steps"), list):
            raise YAMLValidationError(
                f"The check collection '{name}' must have a 'steps' list, got: {collection!r}"
            )
        collections[name] = collection["steps"]
    return collections


def _flatten(config: dict) -> dict:
    """Turn a composed config into one with the keys of a plain YAML config.

    The steps of each collection under `checks` are joined in the order the collections were
    selected, followed by the config's own `steps`. The `checks` key is removed.
    """
    steps = [step for collection in _collections(config).values() for step in collection]
    own_steps = config.get("steps") or []
    if not isinstance(own_steps, list):
        # (left as it is, for the error that a `steps` that isn't a list gets)
        return config
    steps.extend(own_steps)

    if steps:
        config["steps"] = steps
    return config


def _compose(
    config: str | Path | None,
    overrides: Iterable[str] | None,
    config_dir: str | Path | None,
    vars: Mapping[str, Any] | None = None,
) -> dict:
    """Compose a config, without checking that the result is a valid config of any kind.

    The result has the selected check collections under `checks`. The `vars` key is removed.
    """
    backend = _backend()

    from omegaconf import OmegaConf

    config_store = import_module(f"{backend.__name__}.core.config_store").ConfigStore.instance()

    overrides = list(overrides or [])
    search_path = []

    # A config file that was composed before is stored again (with what it has now). From lerna
    # 2.3, that warns unless `replace=True` is given (which older versions don't take).
    replace = (
        {"replace": True} if "replace" in inspect.signature(config_store.store).parameters else {}
    )

    try:
        if config is not None:
            path = Path(config).resolve()
            config_store.store(
                group=_FILE_GROUP,
                name=path.stem,
                node=OmegaConf.load(path),
                package="_global_",
                **replace,
            )
            overrides.insert(0, f"+{_FILE_GROUP}={_quoted(path.stem)}")
            search_path.append(path.parent)

        if config_dir is not None:
            if not Path(config_dir).is_dir():
                raise YAMLValidationError(f"The config directory '{config_dir}' doesn't exist.")
            search_path.append(Path(config_dir).resolve())

        if search_path:
            _check_built_in_names(search_path)
            entries = ",".join(_quoted(f"file://{directory}") for directory in search_path)
            overrides.insert(0, f"hydra.searchpath=[{entries}]")

        global_hydra = import_module(f"{backend.__name__}.core.global_hydra").GlobalHydra
        run_mode = import_module(f"{backend.__name__}.types").RunMode.RUN

        # A composition can't be started while another one is active, as it is in an application
        # that's configured with Hydra itself, so that one is set aside until this one is done
        outer = global_hydra.instance().hydra
        global_hydra.instance().clear()

        kwargs = {"version_base": None} if _takes_version_base(backend) else {}
        try:
            with backend.initialize_config_dir(config_dir=str(_CONF_DIR), **kwargs):
                config_loader = global_hydra.instance().config_loader()
                defaults = config_loader.compute_defaults_list(
                    "pointblank", overrides=overrides, run_mode=run_mode
                )
                _check_collection_packages(defaults.defaults)
                if backend.__name__ == "lerna":
                    _check_lerna_keys(config_loader.get_sources(), search_path, defaults.defaults)
                composed = backend.compose("pointblank", overrides=overrides)
        finally:
            if outer is not None:
                global_hydra.instance().initialize(outer)

        if vars:
            OmegaConf.set_struct(composed, False)
            OmegaConf.update(composed, "vars", dict(vars), merge=True)

        # A composed config is always a mapping
        resolved = cast(dict, OmegaConf.to_container(composed, resolve=True))
    except YAMLValidationError:
        raise
    except Exception as e:
        group = _unknown_group_in(str(e))
        if group is not None:
            raise _unknown_group_error(group) from e
        group = _group_without_options_in(str(e))
        if group is not None:
            raise _no_option_error(group, overrides) from e
        raise YAMLValidationError(f"Error composing configuration: {e}") from e

    # With a `+`, a group that doesn't exist (or one of Pointblank's that has no options on the
    # search path) is added as a key with its name
    for key in resolved:
        if isinstance(key, str) and key.startswith("pointblank/"):
            group = "/".join(key.split("/")[:2])
            if group in _groups():
                raise _no_option_error(group, overrides)
            raise _unknown_group_error(group)

    resolved.pop("vars", None)
    return resolved


def _target_not_allowed_error(target: Any) -> YAMLValidationError:
    return YAMLValidationError(
        f"This YAML config has a `_target_` ('{target}'), which imports and calls Python code "
        "and isn't run unless you allow it. A target can do anything your Python session can "
        "(read and write files, run commands), so only allow it for configs you trust: use "
        "`allow_python=True` or `pb run --allow-python`."
    )


def _instantiate_targets(value: Any, allow_python: bool) -> Any:
    """Replace each mapping that has a `_target_` key with the object it describes.

    The object is made by Hydra's `instantiate()`: `_target_` is the import path of a callable,
    which is called with the other keys as its arguments (or, with `_partial_: true`, made into
    a `functools.partial`). This imports and calls whatever a config names, so it's only done
    with `allow_python=True`, like the Python code of a `python:` block. An application that has
    set an execution whitelist limits the targets further.
    """
    if isinstance(value, list):
        return [_instantiate_targets(item, allow_python) for item in value]
    if not isinstance(value, dict):
        return value
    if "_target_" not in value:
        return {key: _instantiate_targets(item, allow_python) for key, item in value.items()}
    if not allow_python:
        raise _target_not_allowed_error(value["_target_"])

    instantiate = import_module(f"{_backend().__name__}.utils").instantiate
    try:
        with warnings.catch_warnings():
            # `lerna` warns when a target is instantiated and no execution whitelist is set.
            # Targets are allowed here by `allow_python=True`, but a whitelist that the
            # application has set with `execution_whitelist()` still applies
            warnings.filterwarnings(
                "ignore", message=r".*instantiate\(\) resolved _target_", category=UserWarning
            )
            # Without `_convert_: all`, the object would get its arguments as OmegaConf containers
            return instantiate({"_convert_": "all", **value})
    except Exception as e:
        raise YAMLValidationError(
            f"Error instantiating the target '{value['_target_']}': {e}"
        ) from e


def _step_mappings(steps: list[Any]) -> list[Any]:
    """Write steps that are only a method name (e.g., `rows_distinct`) as mappings."""
    if not isinstance(steps, list):
        # (left as it is, for the error that a `steps` that isn't a list gets)
        return steps
    return [{step: None} if isinstance(step, str) else step for step in steps]


def _expanded_steps(step: Step) -> list[Step]:
    """Expand a step bundle (e.g., `rag.corpus_checks`) into its steps, called as written."""
    if step.method not in _STEP_BUNDLES:
        return [step]
    try:
        return _bundle_function(step.method)(**step.kwargs)._steps
    except (TypeError, ValueError) as e:
        raise YAMLValidationError(f"The steps of `{step.method}` couldn't be made: {e}") from e


def _compose_contract(
    path: str | Path,
    overrides: Iterable[str] | None,
    config_dir: str | Path | None,
    allow_python: bool = False,
) -> dict:
    """Compose a contract file into the dictionary that `Contract.from_dict()` reads."""
    composed = _flatten(_compose(path, overrides, config_dir))
    if "contract" in composed:
        raise ValueError(
            "A contract file with a `defaults:` list must have the contract's fields at the top "
            "level of the file, not under a `contract` key."
        )
    if "steps" in composed:
        composed["steps"] = _step_mappings(composed["steps"])
    return _instantiate_targets(composed, allow_python)


def _compose_pipeline(
    path: str | Path,
    overrides: Iterable[str] | None,
    config_dir: str | Path | None,
    allow_python: bool = False,
) -> dict:
    """Compose a pipeline file into the dictionary that `Pipeline.from_dict()` reads.

    A pipeline has two lists of steps, so each contract names the collections it uses in a
    `checks:` list. Their steps are placed before the contract's own. A selected thresholds
    preset becomes the thresholds of the pipeline, unless the file sets those itself.
    """
    composed = _compose(path, overrides, config_dir)
    collections = _collections(composed)

    used = set()
    for side in ("source", "target"):
        contract = composed.get(side)
        if not isinstance(contract, dict):
            continue
        names = contract.pop("checks", None) or []
        steps = []
        for name in [names] if isinstance(names, str) else names:
            if name not in collections:
                raise YAMLValidationError(
                    f"The {side} contract uses the check collection '{name}', which isn't "
                    f"selected. The selected collections are: {sorted(collections)}."
                )
            steps.extend(collections[name])
            used.add(name)
        own_steps = contract.get("steps") or []
        if not isinstance(own_steps, list):
            # (left as it is, for the error that a `steps` that isn't a list gets)
            continue
        steps.extend(own_steps)
        if steps:
            contract["steps"] = _step_mappings(steps)

    unused = sorted(set(collections) - used)
    if unused:
        raise YAMLValidationError(
            f"The check collections {unused} are selected, but aren't in the `checks:` list "
            "of the source or the target contract."
        )

    thresholds = composed.pop("thresholds", None)
    if thresholds is not None:
        composed["pipeline"] = {"thresholds": thresholds, **(composed.get("pipeline") or {})}

    return _instantiate_targets(composed, allow_python)


def hydra_compose(
    config: str | Path | None = None,
    overrides: Iterable[str] | None = None,
    config_dir: str | Path | None = None,
) -> dict:
    """Compose a validation configuration with Hydra.

    Parameters
    ----------
    config
        The path to a YAML file to compose. Its `defaults:` list selects options from config
        groups, which are looked up in the file's directory, in `config_dir=`, and in the config
        trees that installed packages have put on the Hydra search path. Without a file, the
        configuration is made up of the groups selected in `overrides=`.
    overrides
        Hydra overrides, such as `"pointblank/thresholds=strict"` to select a group option or
        `"thresholds.warning=0.2"` to set a value. These take precedence over the file.
    config_dir
        A directory to add to the search path.

    Returns
    -------
    dict
        A configuration with the same keys as a plain YAML configuration. A mapping with a
        `_target_` key is left as it is, so nothing in the configuration is imported or run.
        Interpolations are resolved, including `${oc.env:NAME}`, which reads an environment
        variable, so a configuration from a source you don't trust can put the value of any
        variable (a secret among them) into a label or brief.

    Raises
    ------
    ImportError
        If neither `hydra-core` nor `lerna` is installed.
    YAMLValidationError
        If the configuration can't be composed, or the result isn't a valid configuration.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's write a check collection and a configuration that selects it to a temporary directory.
    The configuration also selects the `small_table` dataset and the `strict` thresholds, which
    are options that come with Pointblank.

    ```{python}
    import pointblank as pb
    import tempfile
    from pathlib import Path

    config_dir = Path(tempfile.mkdtemp())
    (config_dir / "pointblank" / "checks").mkdir(parents=True)

    (config_dir / "pointblank" / "checks" / "ids.yaml").write_text('''
    # @package checks.ids
    steps:
    - col_vals_not_null:
        columns: ${vars.id_column}
    ''')

    (config_dir / "small_table.yaml").write_text('''
    defaults:
    - override /pointblank/tbl: small_table
    - override /pointblank/thresholds: strict
    - override /pointblank/checks:
        - ids
    - _self_

    vars:
      id_column: a

    steps:
    - rows_distinct
    ''')

    pb.hydra_compose(config_dir / "small_table.yaml")
    ```

    The result has the keys of a plain YAML configuration. The step of the collection comes
    before the step of the configuration, and `${vars.id_column}` has been replaced.

    An override selects a different option of a group, or sets a value:

    ```{python}
    pb.hydra_compose(
        config_dir / "small_table.yaml",
        overrides=["pointblank/thresholds=lenient", "vars.id_column=b"],
    )
    ```

    The thresholds are now those of the `lenient` preset, and the step of the collection checks
    column `b`. A composed configuration can be saved as a plain YAML file, or run with
    [`hydra_interrogate()`](`pointblank.hydra_interrogate`). A configuration with a `_target_` is
    the exception, since its targets are only made into objects when the file it was composed
    from is run.
    """
    flattened = _flatten(_compose(config, overrides, config_dir))
    YAMLValidator()._validate_schema(flattened)
    return flattened


def hydra_interrogate(
    config: str | Path | None = None,
    overrides: Iterable[str] | None = None,
    config_dir: str | Path | None = None,
    set_tbl: Any = None,
    namespaces: Iterable[str] | Mapping[str, str] | None = None,
    allow_python: bool = False,
) -> Validate:
    """Compose a validation configuration with Hydra and run it.

    This composes the configuration with [`hydra_compose()`](`pointblank.hydra_compose`) and
    then does what [`yaml_interrogate()`](`pointblank.yaml_interrogate`) does with a plain YAML
    configuration. To add steps to the validation before it runs, use
    [`hydra_validate()`](`pointblank.hydra_validate`), which builds it without interrogating it.

    Parameters
    ----------
    config
        The path to a YAML file to compose (see `hydra_compose()`).
    overrides
        Hydra overrides (see `hydra_compose()`).
    config_dir
        A directory to add to the search path.
    set_tbl
        A table to validate in place of the one in the configuration.
    namespaces
        Modules to make available to Python code in the configuration, as a mapping of aliases
        to module names or a list of module names. This only has an effect with
        `allow_python=True`.
    allow_python
        Whether to run the Python code in the configuration (see `hydra_validate()`). Only set
        it for configurations that you trust.

    Returns
    -------
    Validate
        The interrogated validation.

    Raises
    ------
    ImportError
        If neither `hydra-core` nor `lerna` is installed.
    YAMLValidationError
        If the configuration can't be composed, isn't valid, or can't be run.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's write a check collection and a configuration that selects it to a temporary directory.
    The configuration also selects the `small_table` dataset and the `standard` thresholds, which
    are options that come with Pointblank.

    ```{python}
    import pointblank as pb
    import tempfile
    from pathlib import Path

    config_dir = Path(tempfile.mkdtemp())
    (config_dir / "pointblank" / "checks").mkdir(parents=True)

    (config_dir / "pointblank" / "checks" / "ids.yaml").write_text('''
    # @package checks.ids
    steps:
    - col_vals_not_null:
        columns: ${vars.id_column}
    ''')

    (config_dir / "small_table.yaml").write_text('''
    defaults:
    - override /pointblank/tbl: small_table
    - override /pointblank/thresholds: standard
    - override /pointblank/checks:
        - ids
    - _self_

    vars:
      id_column: a

    steps:
    - rows_distinct
    ''')

    pb.hydra_interrogate(config_dir / "small_table.yaml")
    ```

    The validation has the step of the collection, followed by the step of the configuration.
    Overrides change what's selected for one run. Here the same checks are run on another column
    with the `strict` thresholds:

    ```{python}
    pb.hydra_interrogate(
        config_dir / "small_table.yaml",
        overrides=["pointblank/thresholds=strict", "vars.id_column=c"],
    )
    ```

    Column `c` has two missing values, so the first step now fails for two of the 13 test units,
    which is enough to reach all three levels of the `strict` thresholds.
    """
    return hydra_validate(
        config,
        overrides=overrides,
        config_dir=config_dir,
        set_tbl=set_tbl,
        namespaces=namespaces,
        allow_python=allow_python,
    ).interrogate()


def hydra_validate(
    config: str | Path | None = None,
    overrides: Iterable[str] | None = None,
    config_dir: str | Path | None = None,
    set_tbl: Any = None,
    namespaces: Iterable[str] | Mapping[str, str] | None = None,
    allow_python: bool = False,
) -> Validate:
    """Compose a validation configuration with Hydra and build it, without running it.

    This does what [`hydra_interrogate()`](`pointblank.hydra_interrogate`) does, up to the
    interrogation: the result is a validation with the steps of the configuration that hasn't
    been interrogated. Steps can be added to it before `interrogate()` is called, and it can be
    interrogated where it's needed (e.g., by a workflow runner that builds the validation in one
    place and runs it in another).

    Parameters
    ----------
    config
        The path to a YAML file to compose (see `hydra_compose()`).
    overrides
        Hydra overrides (see `hydra_compose()`).
    config_dir
        A directory to add to the search path.
    set_tbl
        A table to validate in place of the one in the configuration.
    namespaces
        Modules to make available to Python code in the configuration, as a mapping of aliases
        to module names or a list of module names. This only has an effect with
        `allow_python=True`.
    allow_python
        Whether to run the Python code in the configuration: the code of `python:` blocks (see
        `yaml_interrogate()`), and the mappings with a `_target_` key, which are made into the
        Python objects they describe. Without this, a configuration with such code raises an
        error. Only set it for configurations that you trust. Environment variables in
        `${oc.env:NAME}` interpolations are read either way (see `hydra_compose()`).

    Returns
    -------
    Validate
        The validation, not yet interrogated.

    Raises
    ------
    ImportError
        If neither `hydra-core` nor `lerna` is installed.
    YAMLValidationError
        If the configuration can't be composed, isn't valid, or can't be built.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's write a configuration that selects the `small_table` dataset, which comes with
    Pointblank, to a temporary directory.

    ```{python}
    import pointblank as pb
    import tempfile
    from pathlib import Path

    config_dir = Path(tempfile.mkdtemp())

    (config_dir / "small_table.yaml").write_text('''
    defaults:
    - override /pointblank/tbl: small_table
    - _self_

    steps:
    - rows_distinct
    ''')

    validation = pb.hydra_validate(config_dir / "small_table.yaml")
    ```

    The validation has the step of the configuration but hasn't been run, so a step can be added
    to it first:

    ```{python}
    validation.col_vals_gt(columns="d", value=100).interrogate()
    ```

    The `rows_distinct` step of the configuration fails for the two duplicate rows of
    `small_table`, and the added `col_vals_gt()` step passes, since every value of `d` is greater
    than 100.
    """
    composed = hydra_compose(config, overrides=overrides, config_dir=config_dir)

    if set_tbl is not None:
        # The config's table isn't used, so a target that would load it is left alone
        composed = {**composed, "tbl": None}
    composed = _instantiate_targets(composed, allow_python)
    return YAMLValidator().build_validation(
        composed, namespaces=namespaces, tbl=set_tbl, allow_python=allow_python
    )


def hydra_ablation(
    config: str | Path | None = None,
    overrides: Iterable[str] | None = None,
    config_dir: str | Path | None = None,
    evaluate: Any = None,
    set_tbl: Any = None,
    holdout: Any = None,
    namespaces: Iterable[str] | Mapping[str, str] | None = None,
    allow_python: bool = False,
) -> Ablation:
    """Compose a configuration with Hydra and set up the ablation in it.

    This composes the configuration with [`hydra_compose()`](`pointblank.hydra_compose`) and
    then does what [`yaml_ablation()`](`pointblank.yaml_ablation`) does with a plain YAML
    configuration: it interrogates the validation and sets up the
    [`Ablation`](`pointblank.Ablation`) that the composed `ablation:` block describes, ready to
    [`run()`](`pointblank.Ablation.run`). The block can be written in the configuration file or
    selected as an option of the `pointblank/ablation` group, so that one validation can be
    measured in several ways by changing the selection.

    Parameters
    ----------
    config
        The path to a YAML file to compose (see `hydra_compose()`).
    overrides
        Hydra overrides (see `hydra_compose()`).
    config_dir
        A directory to add to the search path.
    evaluate
        The `evaluate=` function of the ablation. If given, it's used in place of the block's
        `evaluate:` (which is then not imported), so that the configuration can be used without
        `allow_python=True`.
    set_tbl
        A table to validate in place of the one in the configuration.
    holdout
        A table to use in place of the block's `holdout:` (as in `yaml_ablation()`).
    namespaces
        Modules to make available to Python code in the configuration, as a mapping of aliases
        to module names or a list of module names. This only has an effect with
        `allow_python=True`.
    allow_python
        Whether to run the Python code in the configuration: the code of `python:` blocks, the
        mappings with a `_target_` key (see `hydra_interrogate()`), and the block's `evaluate:`,
        which imports a function. Without this, a configuration with such code raises an error.
        Only set it for configurations that you trust.

    Returns
    -------
    Ablation
        The ablation, with its variants added but not yet run.

    Raises
    ------
    ImportError
        If neither `hydra-core` nor `lerna` is installed.
    YAMLValidationError
        If the configuration can't be composed, isn't valid, has no `ablation:` block, or has
        Python code without `allow_python=True`.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False)
    ```

    Let's write an option of the `pointblank/ablation` group and a configuration that selects
    it to a temporary directory. The configuration validates the `small_table` dataset, an option
    that comes with Pointblank.

    ```{python}
    import pointblank as pb
    import tempfile
    from pathlib import Path

    config_dir = Path(tempfile.mkdtemp())
    (config_dir / "pointblank" / "ablation").mkdir(parents=True)

    (config_dir / "pointblank" / "ablation" / "drop_each.yaml").write_text('''
    # @package ablation
    metric: error
    higher_is_better: false
    strategies:
    - drop_each
    ''')

    (config_dir / "small_table.yaml").write_text('''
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
    ''')
    ```

    The `evaluate()` function is passed from Python, so the configuration doesn't need
    `allow_python=True`.

    ```{python}
    def evaluate(train, *, seed):
        sample = train.sample(fraction=1.0, with_replacement=True, seed=seed)
        return abs(sample["d"].mean() - 2000)

    ablation = pb.hydra_ablation(config_dir / "small_table.yaml", evaluate=evaluate)

    ablation.run()
    ```

    The ablation was set up from the selected option, with a variant for each step of the
    validation. Another option of the group, or an override like `ablation.strategies=[drop_all]`,
    changes how the same validation is measured. A key that the option doesn't set is added with a
    leading `+`, as in `+ablation.repeats=10`.

    See Also
    --------
    yaml_ablation : Set up an ablation from a YAML configuration.
    hydra_interrogate : Compose a validation configuration with Hydra and run it.
    Ablation : Measure how the rows that fail validation steps affect a model trained on the data.
    """
    composed = hydra_compose(config, overrides=overrides, config_dir=config_dir)
    if "ablation" not in composed:
        raise YAMLValidationError(
            "The composed configuration has no `ablation:` block. Write one in the file, or "
            "select an option of the `pointblank/ablation` group."
        )

    # The table, the holdout set and the `evaluate()` function that are given here replace those
    # of the config, so the targets that would make them are left alone
    if set_tbl is not None:
        composed["tbl"] = None
    if holdout is not None:
        composed["ablation"] = {**composed["ablation"], "holdout": None}
    if evaluate is not None:
        composed["ablation"] = {**composed["ablation"], "evaluate": None}
    composed = _instantiate_targets(composed, allow_python)

    return _ablation_from_config(
        YAMLValidator(),
        composed,
        evaluate=evaluate,
        set_tbl=set_tbl,
        holdout=holdout,
        namespaces=namespaces,
        allow_python=allow_python,
        caller="hydra_ablation",
    )


def hydra_steps(
    name: str,
    vars: Mapping[str, Any] | None = None,
    config_dir: str | Path | None = None,
    allow_python: bool = False,
) -> Steps:
    """Get a check collection as a `Steps` object.

    A check collection is an option of the `pointblank/checks` config group: a YAML file with a
    list of validation steps, in a project's own directory or in the config tree of an installed
    package. This gets the steps of one collection for use in a validation that's written in
    Python, where they're added with [`Validate.add_steps()`](`pointblank.Validate.add_steps`).

    The arguments of each step are used as they're written in the collection, as they are for
    the steps of a [`Contract`](`pointblank.Contract`), so the `python:` blocks of a collection
    aren't run. A step bundle, such as `rag.corpus_checks`, is expanded into the steps that
    [`rag.corpus_checks()`](`pointblank.rag.corpus_checks`) makes with those arguments.

    Parameters
    ----------
    name
        The collection, as it's selected in a `defaults:` list (e.g., `"ids"` or `"acme/emails"`).
    vars
        Values for the `${vars.<name>}` interpolations in the collection.
    config_dir
        A directory to add to the search path.
    allow_python
        Whether to make the mappings with a `_target_` key into the Python objects they describe
        (such as a custom check that a package provides). Without this, a collection with a
        `_target_` raises an error. Only set it for collections that you trust.

    Returns
    -------
    Steps
        The steps of the collection.

    Raises
    ------
    ImportError
        If neither `hydra-core` nor `lerna` is installed.
    YAMLValidationError
        If there's no such collection, it has an interpolation with no value, or the steps of a
        step bundle in it can't be made.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's write a check collection to a temporary directory. The column it checks is left as a
    variable.

    ```{python}
    import pointblank as pb
    import tempfile
    from pathlib import Path

    config_dir = Path(tempfile.mkdtemp())
    (config_dir / "pointblank" / "checks").mkdir(parents=True)

    (config_dir / "pointblank" / "checks" / "ids.yaml").write_text('''
    # @package checks.ids
    steps:
    - col_vals_not_null:
        columns: ${vars.id_column}
    - rows_distinct:
        columns_subset: ${vars.id_column}
    ''')

    id_checks = pb.hydra_steps("ids", vars={"id_column": "a"}, config_dir=config_dir)
    id_checks
    ```

    The steps can be added to any validation, alongside steps that are written in Python:

    ```{python}
    (
        pb.Validate(data=pb.load_dataset("small_table"))
        .add_steps(id_checks)
        .col_vals_gt(columns="d", value=100)
        .interrogate()
    )
    ```

    The two steps of the collection come first in the validation, followed by the step that's
    written in Python.
    """
    composed = _flatten(
        _compose(
            None,
            overrides=[f"{_CHECKS_GROUP}=[{_quoted(name)}]"],
            config_dir=config_dir,
            vars=vars,
        )
    )
    steps = _instantiate_targets(_step_mappings(composed.get("steps") or []), allow_python)
    return Steps([each for step in steps for each in _expanded_steps(Step.from_dict(step))])
