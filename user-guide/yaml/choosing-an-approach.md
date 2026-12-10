# Choosing an Approach

A validation can be written in YAML in several ways, and the steps in it can also be kept in
Python or in a data contract. Each way gives the same kind of validation. They differ in how the
parts of a validation are stored, shared between validations, and changed for one run. This page
helps you choose between them.

Start with the simplest one that does what you need. Steps are written the same way in every YAML
form, contracts included, so moving to another one later doesn't mean rewriting them.

# At a Glance

| If you want to...                                                                        | Use                                                         | Run it with                                                                                                                                          |
| ---------------------------------------------------------------------------------------- | ----------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| Validate one table with a fixed set of checks                                            | a plain YAML config                                         | [yaml\_interrogate()](../../reference/yaml_interrogate.md#pointblank.yaml_interrogate), `pb run`                                                     |
| Apply the same checks to several tables                                                  | a template (`tbl: null`)                                    | `yaml_interrogate(..., set_tbl=)`, `pb run --data`                                                                                                   |
| Share checks, thresholds, and tables between configs, and change any of them for one run | a composed config                                           | [hydra\_interrogate()](../../reference/hydra_interrogate.md#pointblank.hydra_interrogate), `pb run` with overrides                                   |
| Reuse a group of steps in validations written in Python                                  | a [Steps](../../reference/Steps.md#pointblank.Steps) object | [Validate.add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps)                                                         |
| State what a table must look like where data enters or leaves a process                  | a contract                                                  | [Contract.from\_yaml()](../../reference/pointblank.Contract.from_yaml.md), [Pipeline.from\_yaml()](../../reference/pointblank.Pipeline.from_yaml.md) |

# A Plain YAML Config

A plain config has the table, the steps, and the settings of one validation in one file:

```yaml
tbl: orders.csv
tbl_name: Orders
thresholds:
  warning: 0.05
steps:
  - col_vals_not_null:
      columns: order_id
  - col_vals_gt:
      columns: amount
      value: 0
```

This is the right place to start, and it's often all that's needed: the file can be read and
reviewed by anyone, it needs no extra packages, and [yaml\_to\_python()](../../reference/yaml_to_python.md#pointblank.yaml_to_python) turns it into the
equivalent Python code. See [YAML Validation Workflows](yaml-validation-workflows.md).

A plain config begins to get in the way when the same steps or thresholds are copied into
several files, so that changing a check means finding and editing every copy.

# A Template for Several Tables

When the checks are the same for several tables, write them once with `tbl: null` and give the
table when the validation is run, with `yaml_interrogate(..., set_tbl=)` in Python or
`pb run --data` in the terminal. See
[Reusable Templates with `set_tbl=`](yaml-validation-workflows.md#reusable-templates-with-set_tbl).

A template is reused as a whole: each table gets every step of it. When tables share only some of
their checks, or need different thresholds, a composed config fits better.

# A Composed Config

A composed config is assembled from parts that are kept in separate files: collections of checks,
threshold presets, table definitions, and others. A `defaults:` list selects the parts by name:

```yaml
defaults:
  - override /pointblank/tbl: orders
  - override /pointblank/thresholds: strict
  - override /pointblank/checks:
      - ids
      - amounts
  - _self_

steps:
  - rows_distinct
```

Each part is written once and can be selected by any number of configs. Any selection or value
can be changed for one run with an override, such as `pointblank/thresholds=lenient`, without
editing the file. The parts can also be shared between projects in an installed package.

Composition requires the `hydra` extra (`pip install "pointblank[hydra]"`), and a composed config
is read a little differently from a plain one (e.g., `${` starts an interpolation, and an unquoted
date is read as a string). To see the plain config it composes to, use [hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose) or
`pb compose`. See [Composing Configurations with Hydra](hydra-composition.md), and for a whole
project, [Walkthrough: Checks Shared by Two Tables](composition-walkthrough.md).

A config with a `defaults:` list has to be run with the `hydra_*` functions (or `pb run`, which
composes it). The plain `yaml_*` functions refuse it with an error that says so.

# Steps in Python

A [Steps](../../reference/Steps.md#pointblank.Steps) object holds a group of steps in Python, which [Validate.add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) adds to any
validation. It suits checks that are built in code, or that use Python functions that would be
awkward to write in YAML. See [Composable Steps](../advanced-validation/composable-steps.md).

A check collection of a composed config can be used in Python too: [hydra\_steps()](../../reference/hydra_steps.md#pointblank.hydra_steps) returns it as
a [Steps](../../reference/Steps.md#pointblank.Steps) object, so the same collection serves both the YAML configs and the Python code (see
[Use a Collection in Python Code](hydra-composition.md#use-a-collection-in-python-code)).

# A Contract

A contract states what a table must look like at one point in a process, where the data comes in
or goes out. Along with the steps, it has a schema, an owner and a version, and a setting for what
happens when it's violated. A [Pipeline](../../reference/Pipeline.md#pointblank.Pipeline) checks a contract on each side of a transform. Use a
contract when the expectations are an agreement between the people who produce a table and the
people who use it. See [Data Contracts](../contracts-and-pipelines/contracts.md) and
[YAML Contracts & Pipelines](../contracts-and-pipelines/yaml-contracts.md).

A contract file with a `defaults:` list is composed when it's read, so contracts and pipelines can
select the same check collections as validation configs (see
[Use Collections in a Contract](hydra-composition.md#use-collections-in-a-contract)).

# Measuring What the Steps Do

Any of the YAML configs can also have an `ablation:` block, which describes how to measure the
effect of the validation's steps on a model that's trained on the data. The block is ignored when
the validation is run. [yaml\_ablation()](../../reference/yaml_ablation.md#pointblank.yaml_ablation) sets up the ablation from a plain config, and
[hydra\_ablation()](../../reference/hydra_ablation.md#pointblank.hydra_ablation) from a composed one, where the block can be selected as an option of the
`pointblank/ablation` group. See
[Ablations in YAML](../post-interrogation/data-ablation.md#ablations-in-yaml).
