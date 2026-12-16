# Composing Configurations with Hydra

This guide shows you how to build a YAML validation from parts that are kept in separate files:
collections of checks, threshold presets, and table definitions. Each part is written once and
selected by name, and any of them can be changed when the validation is run.

The composing is done by [Hydra](https://hydra.cc), which is an optional dependency:

```bash
pip install "pointblank[hydra]"
```

The keys, config groups, and built-in options are listed in the
[YAML Reference](yaml-reference.md#composed-configurations). For a small project built from
start to finish, see [Walkthrough: Checks Shared by Two Tables](composition-walkthrough.md).

# Put Shared Checks in a Collection

A check collection is a YAML file with a `steps:` list, written the same way as the steps of any
YAML validation. It goes in a `pointblank/checks/` directory next to your validation configs:

```
config/
├── orders.yaml
└── pointblank/
    └── checks/
        └── ids.yaml
```

```yaml
# config/pointblank/checks/ids.yaml
# @package checks.ids
steps:
  - col_vals_not_null:
      columns: ${vars.id_column}
  - rows_distinct:
      columns_subset: ${vars.id_column}
```

The first line is required. The name after `checks.` identifies the collection and must be
different for each one.

`${vars.id_column}` is replaced by the `id_column` value under `vars` in the config that selects
the collection, so the same checks can be used on tables that name their ID column differently.

# Select Collections in a Validation Config

A validation config selects what it's made of in a `defaults:` list.

```yaml
# config/orders.yaml
defaults:
  - override /pointblank/tbl: small_table
  - override /pointblank/thresholds: standard
  - override /pointblank/checks:
      - ids
  - _self_

vars:
  id_column: a

tbl_name: Orders
steps:
  - col_vals_gt:
      columns: d
      value: 100
```

Each `override` line selects one option of a config group (or a list of them, for
`pointblank/checks`). Here `small_table` and `standard` are options that come with Pointblank, and
`ids` is the collection defined above. `_self_` stands for the values written in this file, and
it's usually the last entry. The values in the file take precedence over those of the selected
options (see [How Composition Works](#how-composition-works)).

The steps of the selected collections come first, in the order they're listed, followed by the
`steps:` of the config itself.

Run the config with [hydra\_interrogate()](../../reference/hydra_interrogate.md#pointblank.hydra_interrogate):

```{.python .cell-code}
import pointblank as pb

pb.hydra_interrogate(config_dir / "orders.yaml")
```

*\[Rich HTML output --- view on the documentation site\]*

# Change a Selection or a Value for One Run

Pass `overrides=` to select a different option of a group, or to set a single value. Overrides
take precedence over what's in the file.

```{.python .cell-code}
pb.hydra_interrogate(
    config_dir / "orders.yaml",
    overrides=[
        "pointblank/thresholds=strict",  # Select another option of a group
        "thresholds.critical=0.5",       # Set one value
        "vars.id_column=b",              # Point the collection at another column
    ],
)
```

*\[Rich HTML output --- view on the documentation site\]*

A value that isn't in the composed config yet needs a `+` in front (e.g.,
`"+vars.date_column=date"`).

# Build a Config Without Running It

[hydra\_validate()](../../reference/hydra_validate.md#pointblank.hydra_validate) takes the same arguments as [hydra\_interrogate()](../../reference/hydra_interrogate.md#pointblank.hydra_interrogate), but returns the validation
before it's interrogated. Steps can be added to it in Python, and it's run with [interrogate()](../../reference/Validate.interrogate.md#pointblank.Validate.interrogate):

```{.python .cell-code}
validation = pb.hydra_validate(config_dir / "orders.yaml")

validation.col_vals_not_null(columns="date").interrogate()
```

*\[Rich HTML output --- view on the documentation site\]*

The fourth step was added to the three steps from the config. This is also how a config is built in
one place and run in another, such as a step of a workflow that's given the table with `set_tbl=`.

# Add Your Own Tables and Thresholds

Options for the other config groups are files in the directory of that group. Each one starts
with the `# @package` header of its group.

```yaml
# config/pointblank/tbl/orders_prod.yaml
# @package _global_
tbl: data/orders.parquet
```

```yaml
# config/pointblank/thresholds/release.yaml
# @package thresholds
warning: 1
critical: 0.02
```

Select them as `pointblank/tbl: orders_prod` and `pointblank/thresholds: release`. An option
can't have the name of one that's built into Pointblank (such as `strict`).

# Add Actions

An option of `pointblank/actions` sets the `actions` (and, if you like, the `final_actions`) of
a validation, written as they are in a plain config. Its header is `# @package _global_`.

```yaml
# config/pointblank/actions/notify.yaml
# @package _global_
actions:
  warning: "Step {step} ({type} on {col}) exceeded the warning threshold"
  highest_only: true
```

Select it in the `defaults:` list as `override /pointblank/actions: notify`, or for one run:

```{.python .cell-code}
validation = pb.hydra_interrogate(
    config_dir / "orders.yaml",
    overrides=["pointblank/actions=notify"],
)
```

```
Step 2 (rows_distinct on a) exceeded the warning threshold
```

Every config that selects the option reports in the same way, and a scheduled job can select a
different option than the one used while writing the checks.

# Share Missing-Value Codes

When several tables code their missing values the same way (e.g., `-99` for a question that
wasn't asked), write the codes once as an option of `pointblank/missing_specs`. The name after
`missing_specs.` in the header is the name that steps use in their `missing:` parameter.

```yaml
# config/pointblank/missing_specs/survey_codes.yaml
# @package missing_specs.survey_codes
reasons:
  -99: not_asked
  -98: refused
```

Any number of these can be selected. The config can also add specs of its own under
`missing_specs:`, or change a selected one, since its values are merged into those of the
options key by key:

```yaml
# config/survey.yaml
defaults:
  - override /pointblank/tbl: survey
  - override /pointblank/missing_specs:
      - survey_codes
  - _self_

missing_specs:
  survey_codes:
    null_reason: skipped           # Added to the selected spec

steps:
  - col_vals_between:
      columns: age
      left: 0
      right: 120
      missing: survey_codes
```

The codes of an option are numbers used as mapping keys, which `lerna` can't read from the files
of options. If composition uses `lerna` (see the
[YAML Reference](yaml-reference.md#functions-and-commands)), an option like this one is refused
with an error. Install `hydra-core`, or write the spec in the config file itself, where its codes
are kept.

# Select an Ablation

An option of `pointblank/ablation` holds an `ablation:` block, which describes how to measure the
effect of the steps on a model (see [Data Ablation](../post-interrogation/data-ablation.md)). Its
header is `# @package ablation`.

```yaml
# config/pointblank/ablation/error_rate.yaml
# @package ablation
metric: error
higher_is_better: false
strategies:
  - drop_each
```

With `override /pointblank/ablation: error_rate` in the `defaults:` list, [hydra\_ablation()](../../reference/hydra_ablation.md#pointblank.hydra_ablation) sets
up the ablation of the composed config. The `evaluate` function can be given in Python, so the
config doesn't need to allow Python code:

```python
ablation = pb.hydra_ablation("config/orders.yaml", evaluate=evaluate)
```

Overrides change the ablation for one run. A key that the option sets is changed as it is
(`ablation.strategies=[drop_all]`), while one that it doesn't set needs a `+`
(`+ablation.repeats=10`).

# Use Environment Variables

`${oc.env:NAME}` is replaced by the value of the environment variable `NAME` when the config is
composed, and `${oc.env:NAME,default}` by `default` when the variable isn't set. This keeps
paths and other settings that differ between machines out of the files:

```yaml
# config/pointblank/tbl/orders_prod.yaml
# @package _global_
tbl: ${oc.env:DATA_DIR,data}/orders.parquet
```

The value of an environment variable is always a string. For a number, such as a threshold,
pass it through `oc.decode`, which reads it as a YAML value:

```yaml
thresholds:
  warning: ${oc.decode:${oc.env:WARN_AT,0.05}}
```

Since the variables are read during composition, `pb compose` and [hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose) show the
values they had.

Environment variables are read whether or not Python code is allowed (see
[Allow Python Code](#allow-python-code)). A config can put the value of any variable, a secret
among them, into a label or a brief, which then shows up in the report. So check a config from a
source you don't trust for `oc.env` before you compose it, or run it where its environment holds
no secrets.

# Run a Composed Config from the Command Line

`pb run` composes any YAML config that has a `defaults:` list. Overrides follow the file name.

```bash
pb run config/orders.yaml
pb run config/orders.yaml pointblank/thresholds=strict thresholds.critical=0.5
pb run config/orders.yaml vars.id_column=b --fail-on error
```

Quote an override that has brackets, since most shells give them a meaning of their own.

Without a file, the config is made up of the options you select. Use `--config-dir` to say where
your config groups are:

```bash
pb run pointblank/tbl=small_table 'pointblank/checks=[ids]' +vars.id_column=a --config-dir config
```

# See What a Config Composes To

`pb compose` prints the composed config instead of running it:

```bash
pb compose config/orders.yaml pointblank/thresholds=strict
```

In Python, [hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose) returns it as a dictionary:

```{.python .cell-code}
import yaml

composed = pb.hydra_compose(config_dir / "orders.yaml", overrides=["pointblank/thresholds=strict"])

print(yaml.safe_dump(composed, sort_keys=False))
```

```
tbl: small_table
thresholds:
  warning: 0.01
  error: 0.05
  critical: 0.1
tbl_name: Orders
steps:
- col_vals_not_null:
    columns: a
- rows_distinct:
    columns_subset: a
- col_vals_gt:
    columns: d
    value: 100
```

The result is a plain YAML config with nothing left to compose. If you save it to a file, it
runs with [yaml\_interrogate()](../../reference/yaml_interrogate.md#pointblank.yaml_interrogate) or `pb run` on a machine that doesn't have Hydra installed, and
it can be reviewed as the full definition of what a run checks. The exception is a config with
`_target_` mappings (see [Use Python Objects in a Config](#use-python-objects-in-a-config)):
these are left as they're written, and only a composed config can run them.

# Keep Config Groups in Another Directory

Config groups are looked up in the directory of the validation config. To use groups that are
somewhere else, pass that directory as `config_dir=` (or `--config-dir` on the command line):

```python
pb.hydra_interrogate("orders.yaml", config_dir="shared/config")
```

To make check collections available to every project that installs a package, see
[Sharing Checks in a Package](sharing-checks-in-a-package.md).

# Use a Collection in Python Code

[hydra\_steps()](../../reference/hydra_steps.md#pointblank.hydra_steps) returns the steps of one collection as a [Steps](../../reference/Steps.md#pointblank.Steps) object, which you can add to a
validation that's written in Python. Give the collection's variables as `vars=`.

```{.python .cell-code}
id_checks = pb.hydra_steps("ids", vars={"id_column": "a"}, config_dir=config_dir)

(
    pb.Validate(data=pb.load_dataset("small_table"))
    .add_steps(id_checks)
    .col_vals_gt(columns="d", value=100)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

# Use Collections in a Contract

A contract file with a `defaults:` list is composed when it's read with [Contract.from\_yaml()](../../reference/pointblank.Contract.from_yaml.md).
Write the contract's fields at the top level of the file:

```yaml
# config/orders_contract.yaml
defaults:
  - override /pointblank/thresholds: strict
  - override /pointblank/checks:
      - ids
  - _self_

vars:
  id_column: order_id

name: orders
version: "1.0.0"
steps:
  - col_vals_gt:
      columns: amount
      value: 0
```

```python
orders_contract = pb.Contract.from_yaml("config/orders_contract.yaml")
```

# Use Collections in a Pipeline

A pipeline file with a `defaults:` list is composed when it's read with [Pipeline.from\_yaml()](../../reference/pointblank.Pipeline.from_yaml.md).
A pipeline has two contracts, so each one names the selected collections it uses in a `checks:`
list. The name of a collection is the one in its `# @package checks.<name>` header.

```yaml
# config/orders_pipeline.yaml
defaults:
  - override /pointblank/thresholds: strict
  - override /pointblank/checks:
      - ids
  - _self_

vars:
  id_column: order_id

pipeline:
  label: Orders
source:
  name: raw_orders
  checks: [ids]
target:
  name: orders
  checks: [ids]
  steps:
    - col_vals_gt:
        columns: amount
        value: 0
```

```python
orders_pipeline = pb.Pipeline.from_yaml("config/orders_pipeline.yaml")
```

The steps of a contract's collections come before its own `steps:`. Every selected collection
has to be used by at least one of the two contracts.

# Use Python Objects in a Config

To use a Python object as a value (a table, a preprocessing function, a custom check), write a
mapping with a `_target_` key. The target is the import path of a callable, and the other keys
are its arguments.

```yaml
tbl:
  _target_: polars.read_parquet
  source: data/orders.parquet

steps:
  - row_count_match:
      count: 5
      pre:
        _target_: polars.DataFrame.head
        _partial_: true
        n: 5
```

Here `tbl` is what `polars.read_parquet("data/orders.parquet")` returns. With
`_partial_: true` the callable isn't called, so `pre` is the function
`polars.DataFrame.head` with `n=5` filled in.

A target imports and calls Python code, so like a `python:` block it isn't run unless you allow
it (see the next section). `pb compose` and [hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose) never run a target: they leave it in
the composed config as it's written.

# Allow Python Code

Python code in a composed config, in `python:` blocks and in `_target_` mappings, isn't run
unless you pass `allow_python=True` to [hydra\_interrogate()](../../reference/hydra_interrogate.md#pointblank.hydra_interrogate) (or to [Contract.from\_yaml()](../../reference/pointblank.Contract.from_yaml.md) or
[Pipeline.from\_yaml()](../../reference/pointblank.Pipeline.from_yaml.md)) or use `pb run --allow-python`. Without it, a config with such code raises
an error. The code runs with full access to your system, so only allow it for configs that you
trust, as you would a Python script.

```python
validation = pb.hydra_interrogate("config/orders.yaml", allow_python=True)
```

```bash
pb run config/orders.yaml --allow-python
```

See
[Allowing Python Code to Run](yaml-validation-workflows.md#allowing-python-code-to-run).

# How Composition Works

Knowing the order in which the parts are put together makes it easier to tell which value ends
up in the composed config, and why.

1.  Composition starts from a base config that comes with Pointblank. Its `defaults:` list has an
    entry for each config group, with no option selected.
2.  Each `override` entry of your file changes the selection of one of those entries. The selected
    options are merged in at the place their `# @package` header names (e.g., a `thresholds` option
    under the top-level `thresholds` key).
3.  The values written in your file are merged in after the options, so they take precedence over
    them. Mappings are merged key by key: a file that sets `thresholds.critical` keeps the [warning](../../reference/Validate.warning.md#pointblank.Validate.warning)
    and [error](../../reference/Validate.error.md#pointblank.Validate.error) of the selected option.
4.  Overrides are applied last, so they take precedence over both.
5.  Interpolations such as `${vars.id_column}` are resolved once everything is merged. That's why
    `vars.id_column=b` on the command line changes the steps of a collection.
6.  The steps of the selected collections are placed before the file's own `steps`, and the
    `checks` and `vars` keys are removed. What's left is a plain config.
7.  The plain config is checked like any other, and `_target_` mappings are replaced by Python
    objects (only with `allow_python=True`).

`pb compose` and [hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose) stop after the check in step 7, so what they show is what a
run uses.

# Troubleshooting

**The `yaml_*` functions say the config has to be composed with Hydra.** The file has a
`defaults:` list, so run it with [hydra\_interrogate()](../../reference/hydra_interrogate.md#pointblank.hydra_interrogate) (or [hydra\_ablation()](../../reference/hydra_ablation.md#pointblank.hydra_ablation),
[hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose), or `pb run`).

**`Could not override 'vars.date_column'. To append to your config use +vars.date_column=…`.** The
override sets a key that isn't in the composed config. If it's meant to be added, put a `+` in
front of it. If the key should already be there, check its spelling.

**`` `pointblank/threshold` isn't one of Pointblank's config groups ``.** The group name is
misspelled. The message suggests the closest group (here, `pointblank/thresholds`) and lists
them all.

**`Could not find 'pointblank/tbl/nope'`.** No option of that name was found. The message lists
the options that are available and the directories that were searched. Check the name of the
file, and that its directory is the config's own directory or the one given as `config_dir=`
(`--config-dir`).

**`Multiple values for pointblank/tbl`.** An entry of the `defaults:` list is missing the
`override` keyword. Write `override /pointblank/tbl: small_table`.

**`Could not override 'pointblank/validation/pointblank/tbl@pointblank.tbl'`.** An entry is
missing the leading `/` of the group, so it was looked up relative to the file. Write
`override /pointblank/tbl: small_table`.

**`Interpolation key 'vars.id_column' not found`.** A selected collection uses a variable that
the config doesn't set. Add it under `vars:`, or give it for one run as `+vars.id_column=a`.
If the text is meant literally, write `\${` instead of `${`.

**`Environment variable 'DATA_DIR' not found`.** Set the variable, or give the interpolation a
default (`${oc.env:DATA_DIR,data}`).

**`Threshold 'warning' must be a number`.** If the value comes from an environment variable, it
is a string. Use `${oc.decode:${oc.env:WARN_AT}}`.

**A check collection must start with a `# @package checks.<name>` header, or two collections are
both packaged as the same name.** Every collection needs the header as its first line, with a
name of its own. The name doesn't have to match the file name.

**An option has the name of one that's built into Pointblank.** A built-in option would be used
in place of the file. Rename the file (e.g., `strict` to `release`).

**A config with a `_target_` isn't run unless you allow it.** Pass `allow_python=True`, or use
`pb run --allow-python`, for a config you trust (see [Allow Python Code](#allow-python-code)).

**An option has a mapping key that isn't a string, which `lerna` drops.** Composition is using
`lerna`, which can't read numeric keys such as the codes of a missing-value spec from the file of
an option (see [Share Missing-Value Codes](#share-missing-value-codes)).

**An override with brackets fails in the terminal.** Quote it, as in
`'pointblank/checks=[ids,amounts]'`.
