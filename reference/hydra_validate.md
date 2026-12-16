# hydra\_validate()

Compose a validation configuration with Hydra and build it, without running it.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/hydra.py#L710-L809)

```python
hydra_validate(
    config=None,
    overrides=None,
    config_dir=None,
    set_tbl=None,
    namespaces=None,
    allow_python=False,
)
```

This does what [`hydra_interrogate()`](hydra_interrogate.md#pointblank.hydra_interrogate) does, up to the
interrogation: the result is a validation with the steps of the configuration that hasn't
been interrogated. Steps can be added to it before [interrogate()](Validate.interrogate.md#pointblank.Validate.interrogate) is called, and it can be
interrogated where it's needed (e.g., by a workflow runner that builds the validation in one
place and runs it in another).

## Parameters

::: {.definition-list}

* `config: str | Path | None = None`
  - The path to a YAML file to compose (see [hydra\_compose()](hydra_compose.md#pointblank.hydra_compose)).
* `overrides: Iterable[str] | None = None`
  - Hydra overrides (see [hydra\_compose()](hydra_compose.md#pointblank.hydra_compose)).
* `config_dir: str | Path | None = None`
  - A directory to add to the search path.
* `set_tbl: Any = None`
  - A table to validate in place of the one in the configuration.
* `namespaces: Iterable[str] | Mapping[str, str] | None = None`
  - Modules to make available to Python code in the configuration, as a mapping of aliases
    to module names or a list of module names. This only has an effect with
    `allow_python=True`.
* `allow_python: bool = False`
  - Whether to run the Python code in the configuration: the code of `python:` blocks (see
    [yaml\_interrogate()](yaml_interrogate.md#pointblank.yaml_interrogate)), and the mappings with a `_target_` key, which are made into the
    Python objects they describe. Without this, a configuration with such code raises an
    error. Only set it for configurations that you trust. Environment variables in
    `${oc.env:NAME}` interpolations are read either way (see [hydra\_compose()](hydra_compose.md#pointblank.hydra_compose)).

:::

## Returns

::: {.definition-list}

* `Validate`
  - The validation, not yet interrogated.

:::

## Raises

::: {.definition-list}

* `ImportError`
  - If neither `hydra-core` nor `lerna` is installed.
* `YAMLValidationError`
  - If the configuration can't be composed, isn't valid, or can't be built.

:::

## Examples

Let's write a configuration that selects the `small_table` dataset, which comes with
Pointblank, to a temporary directory.

```{.python .cell-code}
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

```{.python .cell-code}
validation.col_vals_gt(columns="d", value=100).interrogate()
```

*\[Rich HTML output --- view on the documentation site\]*

The `rows_distinct` step of the configuration fails for the two duplicate rows of
`small_table`, and the added `col_vals_gt()` step passes, since every value of `d` is greater
than 100.
