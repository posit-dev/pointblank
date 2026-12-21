# Finding Differences Between Tables

A very common data question is *how do these two tables differ?* Maybe you refactored a pipeline
and want to know whether its output changed, migrated a table from one database to another, or
received a new extract of a data feed. In each case there's a *source* table (the reference, or the
data you expect) and a *target* table (the data you want to check), and you want to know:

* which records are missing from the target
* which records in the target are extra
* which records have values that differ, and in which columns
* whether the columns themselves (names, types, order) changed

Pointblank answers all of these with the [`compare()`](../../reference/compare.md#pointblank.compare) function, and the same
comparison is available as a validation step through [Validate.tbl\_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) and on the command line
through `pb compare`.

# A First Comparison

Let's make two small tables of orders. The target is a later extract of the same data: one order
had its amount corrected, one order is gone, and a new order has appeared.

```{.python .cell-code}
import polars as pl

source = pl.DataFrame(
    {
        "order_id": [1001, 1002, 1003, 1004, 1005],
        "customer": ["Ana", "Ben", "Cho", "Dev", "Eli"],
        "amount": [25.00, 40.50, 12.75, 99.99, 5.00],
        "status": ["shipped", "shipped", "pending", "shipped", "cancelled"],
    }
)

target = pl.DataFrame(
    {
        "order_id": [1001, 1002, 1004, 1005, 1006],
        "customer": ["Ana", "Ben", "Dev", "Eli", "Fay"],
        "amount": [25.00, 45.50, 99.99, 5.00, 18.25],
        "status": ["shipped", "shipped", "shipped", "cancelled", "pending"],
    }
)
```

Since every order has a unique `order_id`, we'll use it as the *key* to line up the rows of the two
tables:

```{.python .cell-code}
import pointblank as pb

comparison = pb.compare(source, target, keys="order_id")

comparison
```

*\[Rich HTML output --- view on the documentation site\]*

The report's header gives the verdict, a one-line summary of how different the tables are (from
"1 of the 12 compared values differs" to "The tables have no keys in common"), and a breakdown of
the rows. Below it, each section shows one kind of difference: which columns have mismatched values
(and how often), then samples of the changed, missing, and extra rows. For changed rows, only the
differing values are shown, as *old → new* with the numeric difference alongside. When the tables
have no keys in common, the missing and extra keys are listed on a line each, so that an offset
or a difference in how the keys are written is easy to spot.

# Row Statuses

Every row that can be aligned between the two tables gets exactly one status:

| Status    | Meaning                                                                      |
| --------- | ---------------------------------------------------------------------------- |
| `match`   | the row is in both tables and all compared values are equal                  |
| `changed` | the row is in both tables but at least one compared value differs            |
| `missing` | the row is in the source but not in the target                               |
| `extra`   | the row is in the target but not in the source                               |
| `dup_key` | the row's key appears more than once in either table, so it can't be aligned |

The counts are available directly on the [Comparison](../../reference/Comparison.md#pointblank.Comparison) object:

```{.python .cell-code}
comparison.status_counts
```

```
{'match': 3, 'changed': 1, 'missing': 1, 'extra': 1, 'dup_key': 0}
```

```{.python .cell-code}
comparison.n_changed, comparison.n_missing, comparison.n_extra
```

```
(1, 1, 1)
```

A [Comparison](../../reference/Comparison.md#pointblank.Comparison) is truthy only if the tables match, so it can be used directly in a test or an
`if` statement:

```{.python .cell-code}
bool(comparison)
```

```
False
```

# Getting the Differing Rows

Use the [rows()](../../reference/Comparison.rows.md#pointblank.Comparison.rows) method to get the rows with a given status as a table. Changed rows come with a
`<column>_source` and a `<column>_target` column for each compared column:

```{.python .cell-code}
comparison.rows("changed")
```

*\[Rich HTML output --- view on the documentation site\]*

Missing rows come from the source and extra rows from the target:

```{.python .cell-code}
comparison.rows("missing")
```

*\[Rich HTML output --- view on the documentation site\]*

```{.python .cell-code}
comparison.rows("extra")
```

*\[Rich HTML output --- view on the documentation site\]*

Only up to `limit=` rows (100 by default) are collected, so this is safe even for very large
tables. For a per-column view of the mismatches, use [column\_summary()](../../reference/Comparison.column_summary.md#pointblank.Comparison.column_summary):

```{.python .cell-code}
comparison.column_summary()
```

*\[Rich HTML output --- view on the documentation site\]*

Mismatch counts tell you which columns to look at, but not how big the changes are. For
numeric columns, use `comparison.numeric_summary()` to see the paired source and target
ranges and means, the average change (target minus source), and the average and largest
absolute difference. A mean change near zero can hide large differences in both directions;
compare it with the mean absolute difference.

```{.python .cell-code}
comparison.numeric_summary()
```

*\[Rich HTML output --- view on the documentation site\]*

In the order example, four orders have an amount in both extracts. One increased by 5.00
and the other three stayed the same, so `mean_delta` is 1.25 and `max_abs_delta` is 5.00.

The summary uses raw values, even when a difference is within tolerance. Missing and extra
rows and ambiguous duplicate keys do not form pairs. Among aligned rows, `n_pairs` counts
the usable finite pairs for a column and `n_skipped` counts the rest. This summary needs row
alignment, so it is not available for `keys="*"`.

# How Rows Are Aligned

The `keys=` argument decides how the rows of the two tables are lined up:

* **By key** (`keys="order_id"`, or a list for a composite key): rows are matched on the key
  values, so their order doesn't matter. This is the most informative mode, and the one to use
  whenever the data has an identifier.
* **By position** (`keys=None`, the default): the first row of the source is compared with the first
  row of the target, and so on. This suits outputs that are supposed to be identical row for row.
* **As multisets** (`keys="*"`): whole rows are compared regardless of their order, with
  duplicates counted. This is for tables that have no key at all.

Here's what positional alignment makes of the same two tables. Since a row was removed and another
added, most rows no longer line up:

```{.python .cell-code}
pb.compare(source, target).status_counts
```

```
{'match': 1, 'changed': 4, 'missing': 0, 'extra': 0, 'dup_key': 0}
```

## Choosing a Key

A good key identifies the same *entity* in both tables, not just a row within each one. Being unique
in both tables isn't enough. Row numbers, surrogate IDs that an export assigns afresh each time,
and other export-specific identifiers can be unique in both tables yet pair up different records.
Pointblank aligns the rows exactly as the key says, so the comparison is only as meaningful as the
key.

Suppose each extract numbers its rows from 1, and we use that number as the key:

```{.python .cell-code}
source_rows = source.with_row_index("row_id", offset=1)
target_rows = target.with_row_index("row_id", offset=1)

by_row_id = pb.compare(source_rows, target_rows, keys="row_id")

by_row_id.status_counts
```

```
{'match': 1, 'changed': 4, 'missing': 0, 'extra': 0, 'dup_key': 0}
```

Every row found a partner, so the removed order (1003) and the new one (1006) no longer show up as
missing and extra. The changed rows show why: from row 3 onward, each row was paired with a
different order.

```{.python .cell-code}
by_row_id.rows("changed")
```

*\[Rich HTML output --- view on the documentation site\]*

To test a candidate key, compare an identifier that you trust (here, `order_id`) while aligning on
the candidate. Any changed rows show where the candidate pairs different entities:

```{.python .cell-code}
pb.compare(source_rows, target_rows, keys="row_id", columns=["order_id"]).status_counts
```

```
{'match': 2, 'changed': 3, 'missing': 0, 'extra': 0, 'dup_key': 0}
```

To check only that the same entities are present in both tables, compare the trusted identifier on
its own. This is a check of membership, so a full match says nothing about the other columns:

```{.python .cell-code}
pb.compare(source.select("order_id"), target.select("order_id"), keys="order_id").status_counts
```

```
{'match': 4, 'changed': 0, 'missing': 1, 'extra': 1, 'dup_key': 0}
```

# Tolerances, Normalization, and Nulls

Not every difference matters. Numeric and datetime columns can be compared with a tolerance, given
for all numeric columns or per column. An absolute tolerance of `5` absorbs the corrected amount:

```{.python .cell-code}
pb.compare(source, target, keys="order_id", tolerance={"amount": 5}).n_changed
```

```
0
```

Tolerances can be absolute (`atol`), relative to the source value (`rtol`), or both, as in
`tolerance={"amount": {"atol": 0.01, "rtol": 1e-6}}`. Two values are equal if
`|source - target| <= atol + rtol * |source|`. Datetime tolerances are durations like `"1s"`,
`"500ms"`, or `"2m"`.

String values can be normalized before comparing with `normalize=`. For example,
`normalize={"customer": ["strip", "lower"]}` ignores surrounding whitespace and letter case (the
available operations are `"strip"`, `"lower"`, `"upper"`, `"collapse_whitespace"`, and
`{"round": n}`). Reports always show the original values.

By default, two nulls count as equal, and NaN values in floating-point columns are treated as nulls.
Use `null_equal=False` to count two nulls as a difference.

# Schema Differences

Column differences are reported in the *Schema differences* section of the report and in the
`schema_diff` attribute. Suppose the target renamed a column and added another:

```{.python .cell-code}
target_v2 = target.rename({"customer": "customer_name"}).with_columns(
    region=pl.lit("EU")
)

comparison_v2 = pb.compare(source, target_v2, keys="order_id")

comparison_v2.schema_diff
```

```
SchemaDiff(only_in_source=['customer'], only_in_target=['customer_name', 'region'], dtype_changed=[], renamed=[], case_only=[], reordered=False)
```

With the default `schema="strict"`, any schema difference means the tables don't match and every
row counts as failing. Two arguments help here. `column_map=` pairs up renamed columns, and
`schema="common"` compares only the columns that both tables share (still reporting the schema
differences, but without failing any rows):

```{.python .cell-code}
pb.compare(
    source,
    target_v2,
    keys="order_id",
    column_map={"customer": "customer_name"},
    schema="common",
)
```

*\[Rich HTML output --- view on the documentation site\]*

To compare just some of the columns, list them in `columns=`. The schema check is then limited to
the keys and those columns.

A comparison without keys (by position or as multisets) aligns rows through their values alone, so
it needs at least one shared column. If the tables have none, the report marks the comparison
*NO COLUMNS COMPARED*, and no row passes, even with `schema="common"`. A keyed comparison whose only
shared columns are the keys is still useful, since it checks which keys are present in both tables,
so its rows pass as usual.

# Duplicate Keys

A key that appears more than once in either table can't be aligned unambiguously, so its rows get
the `dup_key` status (they always count as failing). By default the report lists the duplicated keys
with their number of occurrences in each table. With `dup_keys="compare"`, the report also compares
the duplicated rows pairwise to show which columns differ between them.

# Table Comparison as a Validation Step

The [tbl\_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) validation method uses the same comparison, which makes it a
validation step like any other: it can have thresholds and actions, and it shows up in the
validation report. The table being validated is the target, and `tbl_compare=` is the source. Every
aligned row is a *test unit*, so thresholds can be set as a proportion of rows:

```{.python .cell-code}
validation = (
    pb.Validate(data=target, tbl_name="orders", thresholds=(0.1, 0.25))
    .tbl_match(tbl_compare=source, keys="order_id")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

`<i class="callout-icon"></i>`{=html}

Note

In Pointblank `v1.0.1` and earlier, [tbl\_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) had a single test unit for
the whole table. Steps still pass or fail in the same situations, but fractional thresholds now
refer to the share of differing rows. To react to *any* difference, as before, use an absolute
threshold of `1`.

Three of the six aligned rows differ, exceeding both the 'warning' and 'error' thresholds. The step
report holds the full comparison:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The data extract for the step contains the failing rows from both tables, with a `_status_` column
and source/target value pairs:

```{.python .cell-code}
validation.get_data_extracts(i=1, frame=True)
```

*\[Rich HTML output --- view on the documentation site\]*

All the comparison arguments (`keys=`, `tolerance=`, `schema=`, and so on) are available in
[tbl\_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match), and they can be written in YAML too:

```yaml
tbl: orders_target.csv
steps:
  - tbl_match:
      tbl_compare: orders_source.csv
      keys: order_id
      tolerance:
        amount: 0.01
```

A table can also be compared with several tables at once, when no single one of them is right but
together they show what's normal: the metrics of a training run, say, against those of reference
runs. That's [col\_vals\_within\_runs()](../../reference/Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs), which checks each value against the
spread of the reference runs\' values at the same key. The
[Checking Training Runs](checking-training-runs.md) guide uses it, with
[tbl\_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) for a run that should give the same numbers as an earlier one.

# Reconciling Aggregates

Sometimes two tables shouldn't have the same rows but should add up to the same numbers: a
warehouse table loaded from a source system, a summary table built from detailed transactions, or
two systems that record the same activity at different levels of detail. For these, the
[tbl\_reconcile()](../../reference/Validate.tbl_reconcile.md#pointblank.Validate.tbl_reconcile) validation method compares *aggregates* instead of rows. It
groups both tables by the `keys=` columns, aggregates the `measures=` columns (with `agg="sum"` by
default, or `"count"`, `"mean"`, `"min"`, or `"max"`), and compares the results group by group. Each
group is a test unit.

Here, the orders in the target have been loaded at a finer grain than in the source, so we
reconcile the total amount per customer:

```{.python .cell-code}
order_lines = pl.DataFrame(
    {
        "order_id": [1001, 1002, 1002, 1004, 1005, 1006],
        "customer": ["Ana", "Ben", "Ben", "Dev", "Eli", "Fay"],
        "amount": [25.00, 40.50, 5.00, 99.99, 5.00, 18.25],
    }
)

validation = (
    pb.Validate(data=order_lines, tbl_name="order_lines")
    .tbl_reconcile(tbl_compare=source, keys="customer", measures="amount")
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

`Ben`\'s two order lines add up to more than his order in the source, `Cho` is missing, and `Fay` is
new. Without `keys=`, [tbl\_reconcile()](../../reference/Validate.tbl_reconcile.md#pointblank.Validate.tbl_reconcile) compares grand totals (a single test
unit), and `agg="count"` without `measures=` compares the number of rows in each group. Tolerances,
`column_map=`, and `partitions=` work as they do in [tbl\_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match). Rows with a
null key form a group of their own, which is matched with the other table's null-key group.

# Exporting the Results

The results can be serialized with [`to_dict()`](../../reference/Comparison.to_dict.md#pointblank.Comparison.to_dict) or
[`to_json()`](../../reference/Comparison.to_json.md#pointblank.Comparison.to_json), which include the counts, the schema differences, and (by
default) samples of the differing rows. If the data could contain sensitive values, leave the
samples out:

```{.python .cell-code}
print(comparison.to_json(samples=False))
```

```
{
  "source_name": "source",
  "target_name": "target",
  "mode": "keyed",
  "keys": [
    "order_id"
  ],
  "compared_columns": [
    "customer",
    "amount",
    "status"
  ],
  "column_map": {},
  "schema_mode": "strict",
  "null_equal": true,
  "partitions": 1,
  "n_source_rows": 5,
  "n_target_rows": 5,
  "n": 6,
  "n_passed": 3,
  "n_failed": 3,
  "identical": false,
  "status_counts": {
    "match": 3,
    "changed": 1,
    "missing": 1,
    "extra": 1,
    "dup_key": 0
  },
  "column_mismatches": {
    "customer": 0,
    "amount": 1,
    "status": 0
  },
  "schema_diff": {
    "matches": true,
    "only_in_source": [],
    "only_in_target": [],
    "dtype_changed": [],
    "renamed": [],
    "case_only": [],
    "reordered": false
  }
}
```

The tabular report can be saved as HTML, like any Great Tables table:

```python
comparison.get_tabular_report().write_raw_html("orders_diff.html")
```

# From the Command Line

The `pb compare` command runs a comparison on files, database tables, or built-in datasets, prints a
summary, and can save the HTML report and the JSON results:

```bash
pb compare orders_source.csv orders_target.csv --key order_id --output-html diff.html
```

Its exit code makes it easy to use in scripts and CI pipelines: `0` if the tables match, `1` if
they differ, and `2` if there was an error. Use `--format json` to print the results as JSON. All
the comparison settings have command-line options (e.g., `--tolerance amount=0.01`,
`--schema common`); see the [`pb compare` reference](../../reference/cli/compare.md) for the
full list.

For tables that are too large to fit in memory, see
[Scaling Up to Large Files](comparing-large-files.md).
