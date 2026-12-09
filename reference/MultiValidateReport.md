# MultiValidateReport

The validation reports of the runs of a [MultiValidate](../reference/MultiValidate.md#pointblank.MultiValidate) object, on one page.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/multivalidate.py#L2628-L2692)

``` python
MultiValidateReport(
    html,
    title,
    lang="en",
)
```

This is what [`MultiValidate.get_tabular_report()`](../reference/MultiValidate.get_tabular_report.md#pointblank.MultiValidate.get_tabular_report) returns. It displays the page in a notebook or a Quarto document, and its methods give the page as HTML text or write it to a file.
