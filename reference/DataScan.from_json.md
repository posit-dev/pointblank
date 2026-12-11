# DataScan.from\_json()

Restore a [DataScan](DataScan.md#pointblank.DataScan) from a JSON string.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/datascan.py#L1039-L1095)

```python
DataScan.from_json(json_string)
```

The JSON string is the one produced by [`to_json()`](DataScan.to_json.md#pointblank.DataScan.to_json). It's
the counterpart to that method for profiles stored as text, such as in a database column
or an API response. To read a JSON file, use
[`load_from_json()`](DataScan.load_from_json.md#pointblank.DataScan.load_from_json).

As with [`from_dict()`](DataScan.from_dict.md#pointblank.DataScan.from_dict), the restored scan has the
statistics but not the data. Values that were written as strings in the JSON (such as
dates) stay strings, except for the NaN and infinite statistics of numeric columns, which
become floats again.

## Parameters

::: {.definition-list}

* `json_string: str`
  - A JSON string as produced by [`to_json()`](DataScan.to_json.md#pointblank.DataScan.to_json).

:::

## Returns

::: {.definition-list}

* `DataScan`
  - A restored [DataScan](DataScan.md#pointblank.DataScan) instance.

:::

## Examples

Suppose the profile of the `small_table` dataset was stored as JSON text some time ago.

```{.python .cell-code}
import pointblank as pb
import polars as pl

small_table = pb.load_dataset(dataset="small_table", tbl_type="polars")

stored_json = pb.DataScan(small_table, tbl_name="small_table").to_json()
```

Restoring it gives a [DataScan](DataScan.md#pointblank.DataScan) that can be queried like the original one:

```{.python .cell-code}
restored = pb.DataScan.from_json(stored_json)

restored.summary_data.select("colname", "n_missing", "n_unique")
```

*\[Rich HTML output --- view on the documentation site\]*

The table name, row count, and every column's statistics come from the JSON, so the
original table isn't needed to answer questions about it later.
