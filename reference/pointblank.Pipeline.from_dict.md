# Pipeline.from\_dict()

Create a pipeline from a dictionary.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/pipeline.py#L1271-L1409)

```python
Pipeline.from_dict(data)
```

This is the reverse of [`to_dict()`](pointblank.Pipeline.to_dict.md). Use it when the
pipeline definition comes from somewhere other than a YAML file, such as a JSON document or
a configuration service. To read a YAML file directly, use
[`from_yaml()`](pointblank.Pipeline.from_yaml.md).

The dictionary can have a `"pipeline"` entry with any of `"label"`, `"thresholds"` (a
mapping of `"warning"`, `"error"`, and `"critical"` to values, or a number for the warning
level or a list of the levels), and `"short_circuit"`.
Settings that are missing get their defaults. The contracts go under `"source"` and
`"target"` in the form read by [`Contract.from_dict()`](pointblank.Contract.from_dict.md).
A contract without a `"direction"` key is given the direction that matches its position,
so `direction:` doesn't need to be repeated in hand-written definitions. Actions and final
actions can't be given in the dictionary. To use them, create a new pipeline with the
parsed contracts and settings plus your actions.

## Parameters

::: {.definition-list}

* `data: dict[str, Any]`
  - A dictionary describing a pipeline, in the form produced by
    [`to_dict()`](pointblank.Pipeline.to_dict.md).

:::

## Returns

::: {.definition-list}

* `Pipeline`
  - A new [Pipeline](Pipeline.md#pointblank.Pipeline) object.

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If the dictionary has neither a `"source"` nor a `"target"` contract, if it or its
    `"pipeline"` entry has a key that isn't one of those listed above, or if a contract is
    invalid (see [`Contract.from_dict()`](pointblank.Contract.from_dict.md)).
* `TypeError`
  - If `data`, its `"pipeline"` entry, or a contract isn't a dictionary, or if a setting has
    the wrong type (such as a `"short_circuit"` that isn't `True` or `False`).

:::

## Examples

Here's a pipeline definition written as JSON. It only has a target contract, so it acts as
an output guard.

```{.python .cell-code}
import json
import pointblank as pb
import polars as pl

pipeline_json = '''
{
  "pipeline": {"label": "Invoice export", "thresholds": {"warning": 1}},
  "target": {
    "name": "invoices",
    "steps": [
      {"col_vals_not_null": {"columns": "invoice_id"}},
      {"col_vals_gt": {"columns": "total", "value": 0}}
    ]
  }
}
'''

export_pipeline = pb.Pipeline.from_dict(json.loads(pipeline_json))

export_pipeline
```

```
Pipeline(
  label='Invoice export',
  target='invoices',
  short_circuit=True
)
```

The target contract didn't specify a direction, so it was given `"target"`. The pipeline
can now check an export:

```{.python .cell-code}
invoices = pl.DataFrame({"invoice_id": ["I-1", "I-2", "I-3"], "total": [120.0, 0.0, 75.5]})

export_pipeline.validate_target(invoices)
```

```
UserWarning: Contract 'invoices' (target) violated: validation has failing steps.
```

*\[Rich HTML output --- view on the documentation site\]*

The invoice with a total of `0.0` fails the [col\_vals\_gt](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt) step and
reaches the warning threshold set in the pipeline definition.
