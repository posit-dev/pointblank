# ccflow Integration

This guide shows you how to run a Pointblank validation as a model in
[ccflow](https://github.com/Point72/ccflow), a framework for configuring and running workflows.
The validation is one that's [composed from a YAML configuration](../yaml/hydra-composition.md),
and as a ccflow model it can be registered and run alongside the other models of a flow.

# Installation

The ccflow integration is an optional dependency. Install it with:

```bash
pip install "pointblank[ccflow]"
```

This adds `ccflow` and the packages that compose configurations.

# Make a Model for a Validation

A [ValidationModel](../../reference/integrations.ccflow.ValidationModel.md#pointblank.integrations.ccflow.ValidationModel) takes what [hydra\_interrogate()](../../reference/hydra_interrogate.md#pointblank.hydra_interrogate) takes: the path of a configuration file,
overrides, and a directory of config groups. Calling the model runs the validation.

```{.python .cell-code}
from ccflow import NullContext
from pointblank.integrations.ccflow import ValidationModel

orders_validation = ValidationModel(
    config=config_dir / "orders.yaml",
    overrides=["pointblank/thresholds=strict"],
)

result = orders_validation(NullContext())
```

The result has the interrogated validation as `validation`, and `all_passed` tells you whether
every test unit of every step passed:

```{.python .cell-code}
result.all_passed
```

```
False
```

```{.python .cell-code}
result.validation
```

*\[Rich HTML output --- view on the documentation site\]*

# Register the Model in a ccflow Configuration

In a ccflow configuration, a model is an entry with a `_target_`. Use
[pointblank.integrations.ccflow.ValidationModel](../../reference/integrations.ccflow.ValidationModel.md#pointblank.integrations.ccflow.ValidationModel) as the target and give the model's fields as
the other keys:

```yaml
orders_validation:
  _target_: pointblank.integrations.ccflow.ValidationModel
  config: config/orders.yaml
  overrides:
    - pointblank/thresholds=strict
```

Loading the configuration puts the model in the registry under its name:

```{.python .cell-code}
from ccflow import ModelRegistry

registry = ModelRegistry.root()
registry.load_config(
    {
        "orders_validation": {
            "_target_": "pointblank.integrations.ccflow.ValidationModel",
            "config": str(config_dir / "orders.yaml"),
            "overrides": ["pointblank/thresholds=strict"],
        }
    }
)

registry["orders_validation"](NullContext()).all_passed
```

```
False
```

# Run the Model with `cfg_run()`

ccflow's `cfg_run()` runs the model that a configuration names as its `callable`. Add the two
keys it reads to the configuration:

```yaml
orders_validation:
  _target_: pointblank.integrations.ccflow.ValidationModel
  config: config/orders.yaml

callable: /orders_validation
context: {}
```

```{.python .cell-code}
from ccflow.utils.hydra import cfg_run

result = cfg_run(
    {
        "orders_validation": {
            "_target_": "pointblank.integrations.ccflow.ValidationModel",
            "config": str(config_dir / "orders.yaml"),
        },
        "callable": "/orders_validation",
        "context": {},
    }
)

result.validation.thresholds
```

```
Thresholds(warning=0.05, error=0.1, critical=0.15)
```

A ccflow application that's configured with Hydra can run the model while its own configuration
is active. The validation's configuration is composed separately from it.

# Allow Python Code

Python code in the validation's configuration, in `python:` blocks and in `_target_` mappings,
isn't run unless the model has `allow_python=True`. See
[Allowing Python Code to Run](../yaml/yaml-validation-workflows.md#allowing-python-code-to-run).

This setting is only about the validation's configuration. The `_target_` entries of the ccflow
configuration itself, such as the one that makes the [ValidationModel](../../reference/integrations.ccflow.ValidationModel.md#pointblank.integrations.ccflow.ValidationModel), are made by ccflow when
it loads the configuration, so `allow_python=` doesn't apply to them.
