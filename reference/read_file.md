# read\_file()

Read a Validate object from disk that was previously saved with [write\_file()](write_file.md#pointblank.write_file).

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L1183-L1350)

```python
read_file(filepath)
```

This function loads a validation object that was previously serialized to disk using the
[write\_file()](write_file.md#pointblank.write_file) function. The validation object will be restored with all its validation results,
metadata, and optionally the source data (if it was saved with `keep_tbl=True`).

`<i class="callout-icon"></i>`{=html}

Warning

The [read\_file()](read_file.md#pointblank.read_file) function is currently experimental. Please report any issues you encounter in
the [Pointblank issue tracker](https://github.com/posit-dev/pointblank/issues).

## Parameters

::: {.definition-list}

* `filepath: str | Path`
  - The path to the saved validation file. Can be a string or Path object.

:::

## Returns

::: {.definition-list}

* `Validate`
  - The restored validation object with all its original state, validation results, and
    metadata.

:::

## Examples

Let's first save a validation object to disk with [write\_file()](write_file.md#pointblank.write_file). We'll use a temporary
directory here, and `keep_tbl=True` saves the target table along with the validation results:

```{.python .cell-code}
import pointblank as pb
import os
import tempfile

validation = (
    pb.Validate(data=pb.load_dataset("small_table"), tbl_name="small_table")
    .col_vals_gt(columns="d", value=1000)
    .col_vals_not_null(columns="c")
    .interrogate()
)

save_dir = tempfile.mkdtemp()
pb.write_file(validation, "my_validation", path=save_dir, keep_tbl=True, quiet=True)
```

Now we can load the validation object from disk with [read\_file()](read_file.md#pointblank.read_file). The filename can be given
without its extension, in which case [read\_file()](read_file.md#pointblank.read_file) looks for `"my_validation.pkl"`:

```{.python .cell-code}
restored = pb.read_file(os.path.join(save_dir, "my_validation"))

restored
```

*\[Rich HTML output --- view on the documentation site\]*

The restored object has the same results as the original: the first step has 6 failing test
units and the second has 2. The loaded validation object retains all its functionality, so we
can, for example, get the rows that failed any step (since the target table was saved):

```{.python .cell-code}
pb.preview(restored.get_sundered_data(type="fail"))
```

*\[Rich HTML output --- view on the documentation site\]*

These are the 8 rows of `small_table` that failed at least one of the two steps. Without
`keep_tbl=True` in [write\_file()](write_file.md#pointblank.write_file), the table wouldn't be saved and methods that need the data,
like [get\_sundered\_data()](Validate.get_sundered_data.md#pointblank.Validate.get_sundered_data), wouldn't be available after loading.

## See Also

::: {.definition-list}

* [write\_file()](write_file.md#pointblank.write_file)
  - Save a validation object to disk for later retrieval with [read\_file()](read_file.md#pointblank.read_file).
* [read\_results()](read_results.md#pointblank.read_results)
  - Read a validation's results from a JSON file written with [write\_results()](write_results.md#pointblank.write_results).
* [from\_files()](MultiValidate.from_files.md#pointblank.MultiValidate.from_files)
  - Read several saved validations into one [MultiValidate](MultiValidate.md#pointblank.MultiValidate) object.

:::
