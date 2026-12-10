# MetadataImport.get\_variable()

Get the metadata of a variable by name.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/metadata/_types.py#L838-L874)

```python
MetadataImport.get_variable(name)
```

## Parameters

::: {.definition-list}

* `name: str`
  - The name of the variable. Names are matched exactly, including case.

:::

## Returns

::: {.definition-list}

* `VariableMetadata`
  - The [`VariableMetadata`](VariableMetadata.md#pointblank.VariableMetadata) of the variable.

:::

## Raises

::: {.definition-list}

* `KeyError`
  - If there's no variable with that name.

:::

## Examples

```{.python .cell-code}
import pointblank as pb

meta = pb.import_metadata(pb.load_metadata_example("weather_csvw.json"))
humidity = meta.get_variable("humidity_pct")

print(humidity.label, humidity.dtype, humidity.min_val, humidity.max_val)
```

```
Relative Humidity (%) Float64 0.0 100.0
```

The CSVW file declares relative humidity as a number from `0` to `100`. Use
[`variable_names`](pointblank.MetadataImport.variable_names.md) to see which names are
available.
