# Contract.from\_yaml()

Read a contract from a YAML file.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/contract.py#L1241-L1405)

```python
Contract.from_yaml(
    path,
    overrides=None,
    config_dir=None,
    allow_python=False,
)
```

Keeping contracts in YAML files separates the definition of "valid data" from the code
that checks it. The files are easy to read, can be reviewed and versioned like any other
change, and can be shared between the teams that produce and consume a dataset. This
method loads such a file into a [Contract](Contract.md#pointblank.Contract), ready to use with
[`validate()`](pointblank.Contract.validate.md) or a [`Pipeline`](Pipeline.md#pointblank.Pipeline).

The file can hold the contract under a top-level `contract:` key, as
[`to_yaml()`](pointblank.Contract.to_yaml.md) writes it, or have the contract fields at the
top level. The fields are the contract's parameter names (see
[`from_dict()`](pointblank.Contract.from_dict.md) for the expected structure). A
hand-written contract file might look like this:

```yaml
contract:
  name: payments
  version: 1.0.0
  owner: billing-team
  schema:
    payment_id: String
    amount: Float64
  steps:
  - col_vals_not_null:
      columns: payment_id
  - col_vals_gt:
      columns: amount
      value: 0
  thresholds:
    warning: 1
```

A file with a `defaults:` list is composed with Hydra first, which lets a contract take
its steps from check collections and its thresholds from a preset (this needs the
`hydra` extra). Such a file has the contract's fields at its top level. See
[`hydra_compose()`](hydra_compose.md#pointblank.hydra_compose) for how a file is composed.

## Parameters

::: {.definition-list}

* `path: str | Path`
  - The path to the YAML file.
* `overrides: Iterable[str] | None = None`
  - Hydra overrides for a file that has a `defaults:` list, such as
    `"pointblank/thresholds=strict"`.
* `config_dir: str | Path | None = None`
  - A directory to add to the search path of a file that has a `defaults:` list.
* `allow_python: bool = False`
  - Whether to make the mappings with a `_target_` key in a file that has a `defaults:`
    list into the Python objects they describe. This imports and calls the code that the
    file names, so only set it for files that you trust. Without it, such a file raises
    an error. Nothing in a file without a `defaults:` list is run.

:::

## Returns

::: {.definition-list}

* `Contract`
  - A new [Contract](Contract.md#pointblank.Contract) object.

:::

## Raises

::: {.definition-list}

* `FileNotFoundError`
  - If no file exists at `path`.
* `ValueError`
  - If the file is empty or isn't a mapping, if it has no contract `name`, if it has a
    field that contracts don't have, or if a field has an invalid value (see
    [`from_dict()`](pointblank.Contract.from_dict.md)).

:::

## Examples

Let's write the contract file shown above to a temporary directory, then load it.

```{.python .cell-code}
import pointblank as pb
import polars as pl
import tempfile
from pathlib import Path

contract_yaml = '''
contract:
  name: payments
  version: 1.0.0
  owner: billing-team
  schema:
    payment_id: String
    amount: Float64
  steps:
  - col_vals_not_null:
      columns: payment_id
  - col_vals_gt:
      columns: amount
      value: 0
  thresholds:
    warning: 1
'''

contract_path = Path(tempfile.mkdtemp()) / "payments.yaml"
contract_path.write_text(contract_yaml)

payments_contract = pb.Contract.from_yaml(contract_path)

payments_contract
```

```
Contract(name='payments', direction='source', version='1.0.0', schema=<defined>, steps=2)
```

The loaded contract works like one defined in Python. Here it is applied to a small
payments table:

```{.python .cell-code}
payments = pl.DataFrame({"payment_id": ["T1", "T2", "T3"], "amount": [50.0, 0.0, 12.5]})

payments_contract.validate(payments)
```

*\[Rich HTML output --- view on the documentation site\]*

The report label, `Contract: payments v1.0.0`, comes from the file. The payment with an
amount of `0.0` fails the [col\_vals\_gt](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt) step and triggers the warning
threshold.
