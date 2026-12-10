# integrations.ccflow.ValidationResult

The result of a [`ValidationModel`](integrations.ccflow.ValidationModel.md#pointblank.integrations.ccflow.ValidationModel).

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/integrations/ccflow.py#L21-L39)

```python
integrations.ccflow.ValidationResult()
```

## Parameters

::: {.definition-list}

* `validation`
  - The interrogated validation. In JSON (with `model_dump_json()`), it's the validation's
    JSON report (see [`get_json_report()`](Validate.get_json_report.md#pointblank.Validate.get_json_report)), without
    the table.
* `all_passed`
  - Whether every test unit of every step passed.

:::
