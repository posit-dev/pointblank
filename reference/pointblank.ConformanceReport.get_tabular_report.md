# ConformanceReport.get\_tabular\_report()

Make a table of the results of the built-in rules.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/metadata/_submission.py#L2664-L2892)

```python
ConformanceReport.get_tabular_report()
```

The table has a row for each rule in the catalog, so it shows at a glance which rules
failed and how many issues each one found. It is how a report of the built-in rules is
shown in a notebook. For the failing records themselves, use
[`get_findings_table()`](pointblank.ConformanceReport.get_findings_table.md) or
[`findings_df()`](pointblank.ConformanceReport.findings_df.md).

Each row has a colored bar for its status (green for a pass, red for a failure, amber for
an error and gray for a rule that is not applicable or not supported), the rule's
identifier, its domain, its type (such as `Record` for a check of values or `Variable` for
a check that variables are present), its number of issues and its description. The
failing rules come first, then the rules with errors, the passing rules and the rules
that are not applicable or not supported. The title has a `PASS` or `FAIL` badge, and the
subtitle has the standard and its version, the agency (if one was given) and the number
of rules with each status.

## Returns

::: {.definition-list}

* `GT`
  - The table, as a [Great Tables](https://posit-dev.github.io/great-tables/) `GT` object.

:::

## Raises

::: {.definition-list}

* `TypeError`
  - If the report isn't of the built-in rules.

:::

## Examples

Let's check a small DM dataset with the built-in rules and make the table:

```{.python .cell-code}
import pointblank as pb
import polars as pl

dm = pl.DataFrame(
    {
        "STUDYID": ["STUDY01"] * 3,
        "DOMAIN": ["DM"] * 3,
        "USUBJID": ["STUDY01-001", "STUDY01-002", "STUDY01-003"],
        "RFSTDTC": ["2024-01-15", "15JAN2024", "2024-01-17"],
        "AGE": [34, 51, -38],
        "SEX": ["M", "F", "FEMALE"],
    }
)

report = pb.validate_sdtmig({"DM": dm})

report.get_tabular_report()
```

*\[Rich HTML output --- view on the documentation site\]*

The ten failing rules are at the top, followed by the passing ones. The table has all 362
rules, so it's long. Displaying `report` itself in a notebook gives the same table.
