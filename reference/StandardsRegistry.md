# StandardsRegistry

A directory of standards, kept as YAML files.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/standard.py#L2338-L2676)

```python
StandardsRegistry(
    path,
    allow_python=False,
)
```

A [StandardsRegistry](StandardsRegistry.md#pointblank.StandardsRegistry) reads every standard in a directory (the `.yaml` and `.yml` files
written by [`Standard.to_yaml()`](Standard.to_yaml.md#pointblank.Standard.to_yaml), or written by hand) and
applies them all to a source at once. Keeping an organization's standards in one directory
under version control makes them the shared, reviewed definition of what its tables should
look like, and a scheduled job can apply the whole registry with
[`apply_all()`](StandardsRegistry.apply_all.md#pointblank.StandardsRegistry.apply_all) (or with
`pb standard apply <directory> --source <source>` on the command line).

The files of subdirectories are read too, so standards can be grouped by domain or team.
Files and directories whose names start with a dot are skipped. Each file holds one
standard, and the names of the standards must be unique within the registry. A file that
holds another kind of YAML (such as a contract, a validation or a Hydra config), with neither
a top-level `standard` key nor a standard's `name`, is skipped with a warning.

## Parameters

::: {.definition-list}

* `path: str | Path`
  - The directory of the standards.
* `allow_python: bool = False`
  - Whether to run Python code in the standards that isn't in the subset that's read
    without running it (see [`Standard.from_yaml()`](Standard.from_yaml.md#pointblank.Standard.from_yaml)).
    Only allow it for standards you trust. The default is `False`.

:::

## Returns

::: {.definition-list}

* `StandardsRegistry`
  - A registry of the standards of the directory, read when it's created.

:::

## Raises

::: {.definition-list}

* `FileNotFoundError`
  - If the directory doesn't exist.
* `NotADirectoryError`
  - If `path=` isn't a directory.
* `ValueError`
  - If a file can't be read as a standard (the message names the file), or two files have
    standards of the same name.

:::

## Warns

::: {.definition-list}

* `UserWarning`
  - If a file holds another kind of YAML, or the directory has no standards.

:::

## Examples

Let's write two standards to a directory: one for email columns and one for the uniqueness
of the dimension tables.

```{.python .cell-code}
import pointblank as pb
import polars as pl
import tempfile
from pathlib import Path

standards_dir = Path(tempfile.mkdtemp())

pb.Standard(
    name="email-fields",
    steps=[pb.Step("col_vals_regex", columns=pb.matches("email"), pattern="^[^@]+@[^@]+$")],
).to_yaml(standards_dir / "email-fields.yaml")

pb.Standard(
    name="dimension-keys",
    steps=[pb.Step("rows_distinct")],
    applies_to=pb.tbl_starts_with("dim_"),
).to_yaml(standards_dir / "dimensions" / "dimension-keys.yaml")

registry = pb.StandardsRegistry(standards_dir)

registry
```

```
StandardsRegistry: /tmp/tmp87m0jfzj (2 standards)
  email-fields    1 step, applies to every table  [email-fields.yaml]
  dimension-keys  1 step, applies to tbl_starts_with('dim_')  [dimensions/dimension-keys.yaml]
```

The standard in the subdirectory was read too. Applying the registry to a source applies
each standard to the tables it selects:

```{.python .cell-code}
tables = {
    "dim_customers": pl.DataFrame({"id": [1, 1], "email": ["a@x.com", "a@x.com"]}),
    "orders": pl.DataFrame({"id": [7], "contact_email": ["not-an-address"]}),
}

results = registry.apply_all(tables)

{name: result.failing_tables() for name, result in results.items()}
```

```
{'email-fields': ['orders'], 'dimension-keys': ['dim_customers']}
```

The duplicate row fails `dim_customers` against the dimension standard, and the malformed
address fails `orders` against the email standard.
