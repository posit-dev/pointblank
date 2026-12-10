# Walkthrough: Checks Shared by Two Tables

This walkthrough builds a small project of composed configs from start to finish. An analytics
team checks two tables every night: `game_revenue`, which has a row for each purchase made in a
mobile game, and `global_sales`, which has a row for each order of an online store. The tables
are different, but some of what's checked is the same for both: every row has to have an ID, and
an amount of money has to be positive and not implausibly large.

Those shared checks are written once, as check collections, and each table gets a short config
that selects them. Along the way we'll change a run without editing a file, look at what a run
checks, set up the nightly job, and use the same checks in Python. The pieces are explained in
more detail in [Composing Configurations with Hydra](hydra-composition.md).

Composition needs the `hydra` extra:

```bash
pip install "pointblank[hydra]"
```

# The Project

When we're done, the project will have these files:

```
config/
├── game_revenue.yaml
├── global_sales.yaml
└── pointblank/
    ├── checks/
    │   ├── amounts.yaml
    │   └── ids.yaml
    ├── tbl/
    │   └── game_revenue_prod.yaml
    └── thresholds/
        └── nightly.yaml
```

The two files at the top are the validation configs, one for each table. Everything under
`pointblank/` is a part that the configs select: check collections in `checks/`, a table
definition in `tbl/`, and a threshold preset in `thresholds/`.

# Write the Shared Checks

The first collection checks that the ID column has no missing values. The column is called
`player_id` in one table and `customer_id` in the other, so the collection refers to it as
`${vars.id_column}`, and each config sets the value.

```yaml
# config/pointblank/checks/ids.yaml
# @package checks.ids
steps:
  - col_vals_not_null:
      columns: ${vars.id_column}
```

The second collection checks the amounts. The largest plausible amount differs between the
tables too, so it's a variable as well.

```yaml
# config/pointblank/checks/amounts.yaml
# @package checks.amounts
steps:
  - col_vals_gt:
      columns: ${vars.amount_column}
      value: 0
  - col_vals_le:
      columns: ${vars.amount_column}
      value: ${vars.max_amount}
```

The first line of each file is its `# @package` header. It's required, and the name after
`checks.` is the name of the collection.

The team also agrees on how many failing rows are acceptable in the nightly runs. That goes in a
threshold preset:

```yaml
# config/pointblank/thresholds/nightly.yaml
# @package thresholds
warning: 0.005
error: 0.02
```

# Write a Config for Each Table

The config for `game_revenue` selects the table, the threshold preset, and both collections in
its `defaults:` list. `game_revenue` is a table that comes with Pointblank, which makes it handy
while the checks are being written. The `vars:` say which columns the collections check, and the
config adds one check of its own, for the type of each purchase.

```yaml
# config/game_revenue.yaml
defaults:
  - override /pointblank/tbl: game_revenue
  - override /pointblank/thresholds: nightly
  - override /pointblank/checks:
      - ids
      - amounts
  - _self_

vars:
  id_column: player_id
  amount_column: item_revenue
  max_amount: 100

tbl_name: Game revenue
steps:
  - col_vals_in_set:
      columns: item_type
      set: [ad, iap]
```

The config for `global_sales` has the same shape, with its own columns, a much larger maximum,
and a check of the order status.

```yaml
# config/global_sales.yaml
defaults:
  - override /pointblank/tbl: global_sales
  - override /pointblank/thresholds: nightly
  - override /pointblank/checks:
      - ids
      - amounts
  - _self_

vars:
  id_column: customer_id
  amount_column: revenue
  max_amount: 1000000

tbl_name: Global sales
steps:
  - col_vals_in_set:
      columns: status
      set: [pending, processing, shipped, delivered, returned, cancelled]
```

Neither config repeats the shared checks or the thresholds. If the team later decides that IDs
also have to be unique, a step added to `ids.yaml` is checked in both tables from then on.

# Run the Validations

[hydra\_interrogate()](../../reference/hydra_interrogate.md#pointblank.hydra_interrogate) composes a config and runs it:

```{.python .cell-code}
import pointblank as pb

pb.hydra_interrogate(config_dir / "game_revenue.yaml")
```

*\[Rich HTML output --- view on the documentation site\]*

The steps of the collections come first, in the order they're selected, followed by the config's
own step. Six purchases are above the maximum of 100, which is fewer than the warning threshold
of 0.5% of the rows, so no step reaches a threshold.

```{.python .cell-code}
pb.hydra_interrogate(config_dir / "global_sales.yaml")
```

*\[Rich HTML output --- view on the documentation site\]*

In `global_sales`, about 0.7% of the orders have no customer ID. That's past the warning
threshold of the `nightly` preset, so the first step has a warning.

# Tighten the Thresholds for One Run

Suppose someone wants to know how `game_revenue` would fare with a stricter warning threshold.
Rather than edit `nightly.yaml`, which both configs use, they can change the value for one run
with an override:

```{.python .cell-code}
pb.hydra_interrogate(
    config_dir / "game_revenue.yaml",
    overrides=["thresholds.warning=0.001"],
)
```

*\[Rich HTML output --- view on the documentation site\]*

Now the six large purchases are enough for a warning. An override can also select another option
of a group, or change a variable. Here the built-in `strict` preset is used in place of `nightly`,
and the maximum amount is lowered to 50:

```{.python .cell-code}
pb.hydra_interrogate(
    config_dir / "game_revenue.yaml",
    overrides=["pointblank/thresholds=strict", "vars.max_amount=50"],
)
```

*\[Rich HTML output --- view on the documentation site\]*

The change to `vars.max_amount` reached the step of the `amounts` collection, since the variables
are filled in after the parts are put together. Neither run changed a file, so the nightly job is
unaffected.

# Review What a Run Checks

With the parts in several files, it's useful to see a whole config in one place, such as when a
change is reviewed. [hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose) returns the composed config, which is a plain config with
nothing left to compose:

```{.python .cell-code}
import yaml

composed = pb.hydra_compose(config_dir / "global_sales.yaml")

print(yaml.safe_dump(composed, sort_keys=False))
```

```
tbl: global_sales
thresholds:
  warning: 0.005
  error: 0.02
tbl_name: Global sales
steps:
- col_vals_not_null:
    columns: customer_id
- col_vals_gt:
    columns: revenue
    value: 0
- col_vals_le:
    columns: revenue
    value: 1000000
- col_vals_in_set:
    columns: status
    set:
    - pending
    - processing
    - shipped
    - delivered
    - returned
    - cancelled
```

The collections\' steps are in place, with the variables filled in, and the thresholds are those
of the preset. On the command line, `pb compose config/global_sales.yaml` prints the same. The
output can be saved to a file and run with [yaml\_interrogate()](../../reference/yaml_interrogate.md#pointblank.yaml_interrogate), even where Hydra isn't installed.

# Run in the Nightly Job

In production, the tables are Parquet files that are written to a directory each night, and the
directory isn't the same on every machine. A table option for the production file reads the
directory from an environment variable:

```yaml
# config/pointblank/tbl/game_revenue_prod.yaml
# @package _global_
tbl: ${oc.env:DATA_DIR}/game_revenue.parquet
```

The nightly job selects this option in place of the built-in table, with an override, and runs
both configs with `pb run`:

```bash
export DATA_DIR=/srv/warehouse/latest

pb run config/game_revenue.yaml pointblank/tbl=game_revenue_prod \
  --fail-on error --write-results results/
pb run config/global_sales.yaml pointblank/tbl=global_sales_prod \
  --fail-on error --write-results results/
```

(A `global_sales_prod.yaml` option is written in the same way.) With `--fail-on error`, the job
exits with a non-zero code when a step reaches the error threshold, so the scheduler can tell
that the night's data needs attention. `--write-results` keeps the results of each run, for
`pb report` to show how the tables have done over time.

The configs themselves are the same ones that were run above. Whoever edits the checks can keep
working against the built-in tables, and the job only differs in where the data comes from.

# Use the Same Checks in Python

A collection can also be used in a validation that's written in Python. Suppose an analyst wants
to check only the in-app purchases of `game_revenue` in a notebook. [hydra\_steps()](../../reference/hydra_steps.md#pointblank.hydra_steps) returns the
`amounts` collection as a [Steps](../../reference/Steps.md#pointblank.Steps) object, with its variables given as `vars=`:

```{.python .cell-code}
import polars as pl

amount_checks = pb.hydra_steps(
    "amounts",
    vars={"amount_column": "item_revenue", "max_amount": 100},
    config_dir=config_dir,
)

purchases = pb.load_dataset("game_revenue").filter(pl.col("item_type") == "iap")

(
    pb.Validate(data=purchases, tbl_name="In-app purchases")
    .add_steps(amount_checks)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

All six of the large amounts are in-app purchases. Since the steps come from `amounts.yaml`, the
analyst's checks change whenever the team's do.

# Wrapping Up

The project ended up with one file for each thing that's decided once (what an ID check is, what
an amount check is, how many failures are acceptable each night, and where the production data
is) and a short config for each table that selects them. To change a shared check or a
threshold, there's one file to edit; to try something different for one run, there's an
override, and [hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose) or `pb compose` shows exactly what a run will check.

From here, the [Composing Configurations with Hydra](hydra-composition.md) guide shows the other
config groups (actions, missing-value codes, and ablations), and
[Sharing Checks in a Package](sharing-checks-in-a-package.md) shows how to make collections
like `ids` and `amounts` available to every project that installs a package.
