# MultiValidateReport.as\_raw\_html()

Get the HTML text of the reports.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/multivalidate.py#L2649-L2675)

```python
MultiValidateReport.as_raw_html(make_page=False)
```

## Parameters

::: {.definition-list}

* `make_page: bool = False`
  - Whether to make a complete HTML page (with `<html>`, `<head>`, and `<body>`
    elements). By default, the HTML is a fragment that can be put in another page.

:::

## Returns

::: {.definition-list}

* `str`
  - The HTML text.

:::
