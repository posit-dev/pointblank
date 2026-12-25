# MetadataImport.get\_codelist()

Get a codelist by name.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/metadata/_types.py#L967-L1004)

```python
MetadataImport.get_codelist(name)
```

The codelists are keyed by name in `codelists`, and a variable that uses one names it in
its `codelist_ref`.

## Parameters

::: {.definition-list}

* `name: str`
  - The name of the codelist, such as `"Sex"`.

:::

## Returns

::: {.definition-list}

* `Codelist`
  - The [`Codelist`](Codelist.md#pointblank.Codelist) with that name.

:::

## Raises

::: {.definition-list}

* `KeyError`
  - If there's no codelist with that name. The error message lists the available names.

:::

## Examples

```{.python .cell-code}
import pointblank as pb

dm = pb.import_metadata(pb.load_metadata_example("define.xml"), dataset="DM")
race_ref = dm.get_variable("RACE").codelist_ref

dm.get_codelist(race_ref).to_set()
```

```
['WHITE',
 'BLACK OR AFRICAN AMERICAN',
 'ASIAN',
 'AMERICAN INDIAN OR ALASKA NATIVE',
 'NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER']
```

Starting from the variable's `codelist_ref` finds the codelist that applies to `RACE`, and
[`to_set()`](Codelist.md#pointblank.Codelist.to_set) gives its permitted values.
