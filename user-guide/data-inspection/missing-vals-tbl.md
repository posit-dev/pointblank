# Missing Values Reporting

Sometimes values just aren't there: they're missing. This can either be expected or another thing to
worry about. Either way, we can dig a little deeper if need be and use the [missing\_vals\_tbl()](../../reference/missing_vals_tbl.md#pointblank.missing_vals_tbl)
function to generate a summary table that can elucidate how many values are missing, and roughly
where.

# Using and Understanding `missing_vals_tbl()`{.qd-no-link}

The missing values table is arranged a lot like the column summary table (generated via the
[col\_summary\_tbl()](../../reference/col_summary_tbl.md#pointblank.col_summary_tbl) function) in that columns of the input table are arranged as rows in the
reporting table. Let's use [missing\_vals\_tbl()](../../reference/missing_vals_tbl.md#pointblank.missing_vals_tbl) on the `nycflights` dataset, which has a lot of
missing values:

```{.python .cell-code}
import pointblank as pb

nycflights = pb.load_dataset(dataset="nycflights", tbl_type="polars")

pb.missing_vals_tbl(nycflights)
```

*\[Rich HTML output --- view on the documentation site\]*

There are 18 columns in `nycflights` and they're arranged down the missing values table as rows. To
the right we see column headers indicating 10 columns that are row sectors. Row sectors are groups
of rows and each sector contains a tenth of the total rows in the table. The leftmost sectors are
the rows at the top of the table whereas the sectors on the right are closer to the bottom. If you'd
like to know which rows make up each row sector, there are details on this in the table footer area
(click the `ROW SECTORS` text or the disclosure triangle).

Now that we know about row sectors, we need to understand the visuals here. A light blue cell
indicates there are no (`0`) missing values within a given row sector of a column. For `nycflights`
we can see that several columns have no missing values at all (i.e., the light blue color makes up
the entire row in the missing values table).

When there are missing values in a column's row sector, you'll be met with a grayscale color. The
proportion of missing values corresponds to the color ramp from light gray to solid black. A missing
value is a `Null` (or `None`, or `NA`), and also a `NaN` in a floating-point column, just as in
`col_vals_null()`, `col_vals_not_null()`, and the other validation methods that check for missing
values. Interestingly, most of the columns that have missing values appear to be related to each other in
terms of the extent of missing values (i.e., the appearance in the reporting table looks roughly the
same, indicating a sort of systematic missingness). These columns are `dep_time`, `dep_delay`,
`arr_time`, `arr_delay`, and `air_time`.

Most of these are flights that were cancelled: with no departure, there's no arrival, no delay,
and no time in the air either. A calendar of the 8,255 flights with no `dep_time` has them on
most days of 2013, and the most of all (472) on February 8, the day of a blizzard:

The odd column out with regard to the distribution of missing values is `tailnum`. By scanning the
row and observing that the grayscale color values are all a little different we see that the degree
of missingness of more variable and not related to the other columns containing missing values.

# Missing Value Tables from the Other Datasets

The `small_table` dataset has only 13 rows to it. Let's use that as a Pandas DataFrame with
[missing\_vals\_tbl()](../../reference/missing_vals_tbl.md#pointblank.missing_vals_tbl):

```{.python .cell-code}
small_table = pb.load_dataset(dataset="small_table", tbl_type="pandas")

pb.missing_vals_tbl(small_table)
```

*\[Rich HTML output --- view on the documentation site\]*

It appears that only column `c` has missing values. And since the table is very small in terms of
row count, most of the row sectors contain only a single row.

The `game_revenue` dataset has *no* missing values. And this can be easily proven by using
[missing\_vals\_tbl()](../../reference/missing_vals_tbl.md#pointblank.missing_vals_tbl) with it:

```{.python .cell-code}
game_revenue = pb.load_dataset(dataset="game_revenue", tbl_type="duckdb")

pb.missing_vals_tbl(game_revenue)
```

*\[Rich HTML output --- view on the documentation site\]*

We see nothing but light blue in this report! The header also indicates that there are no missing
values by displaying a large green check mark (the other report tables provided a count of total
missing values across all columns).

# Structured Missingness by Reason

So far we've treated missingness as binary: a value is either `Null` or it isn't. But real-world
data often encodes *why* a value is absent. Survey data distinguishes *refused* from *not asked*
from *don't know*; clinical and statistical-package data use sentinel codes like `-99`, `".A"`, or
`"NOT DONE"`. Pointblank captures this with the [`MissingSpec`](../../reference/MissingSpec.md#pointblank.MissingSpec) class,
which maps sentinel values to human-readable *reasons*.

When you pass a `missing=` mapping of column names to [MissingSpec](../../reference/MissingSpec.md#pointblank.MissingSpec) objects, [missing\_vals\_tbl()](../../reference/missing_vals_tbl.md#pointblank.missing_vals_tbl)
switches from the sector heatmap to a *structured breakdown*: one row per column with the count and
percentage of complete values and of each missing reason.

`<i class="callout-icon"></i>`{=html}

NoteSupplying `missing=` produces a different report

The structured breakdown is a *distinct visualization*, not an annotated version of the default
sector heatmap. Adding `missing=` changes the table's whole layout. The report title changes too
(from "Missing Values" to "Missing Values by Reason", or "Missing Pattern Heatmap" with
`as_heatmap=True`), and the shared title styling and monospaced column list keep the two views
recognizably part of the same family.

```{.python .cell-code}
import polars as pl

survey = pl.DataFrame(
    {
        "age": [34, -98, 41, -99, 29, -98, 55, None],
        "income": [50000, -99, -1, None, 42000, -99, 38000, 61000],
    }
)

specs = {
    "age": pb.MissingSpec(reasons={-99: "not_asked", -98: "refused", -97: "dont_know"}),
    "income": pb.MissingSpec(reasons={-99: "not_asked", -1: "below_threshold"}),
}

pb.missing_vals_tbl(survey, missing=specs)
```

*\[Rich HTML output --- view on the documentation site\]*

Each [MissingSpec](../../reference/MissingSpec.md#pointblank.MissingSpec) declares the sentinel values for a column and the reason each one represents.
Those declared (coded) reasons are grouped under the **Missing Reasons** spanner. By default, actual
`Null` values are also counted as missing; because those are raw `Null`/`None`/`NA` values (or a
`NaN` in a floating-point column) and *not* part of the spec, they're tallied in a fixed **Null** column at the far right (styled like
**Complete**), rather than as a reason. Set `null_is_missing=False` on the spec if raw nulls should
be treated as real values instead --- then there's no **Null** column at all.

The reason columns are the *union* of reasons across all the specs you provide. When a reason isn't
defined for a particular column, that cell shows an em dash (`--`) rather than `0`. This signals
"not applicable to this column", as distinct from a reason that *is* defined but simply wasn't
observed (which shows `0 (0%)`).

## Blank strings as a reason

In text data, a value is often missing as an empty string (`""`) or one of only whitespace (`" "`)
rather than as a null, as when a form field was left empty. Set `blank_is_missing=True` on the spec
to count these as missing, with the reason given by `blank_reason=` (`"blank"` by default):

```{.python .cell-code}
contacts = pl.DataFrame(
    {
        "email": ["ana@example.com", "", "N/A", "  ", None, "dee@example.com"],
        "phone": ["555-0100", "N/A", "\t", "555-0103", "", "555-0105"],
    }
)

contact_spec = pb.MissingSpec(reasons={"N/A": "not_applicable"}, blank_is_missing=True)

pb.missing_vals_tbl(contacts, missing={"email": contact_spec, "phone": contact_spec})
```

*\[Rich HTML output --- view on the documentation site\]*

Each string column gets a count of its blank values in the **blank** column. A blank string that's
also one of the spec's sentinel values (e.g., `""` given its own reason in `reasons=`) is counted
under that reason instead. Number columns have no blank strings, so a spec with
`blank_is_missing=True` can be shared with them, and their **blank** cell shows an em dash.

## Viewing the pattern as a heatmap

For a more visual read of *where* missingness concentrates, pass `as_heatmap=True`. The reason
columns are then shaded from light to dark by the proportion missing:

```{.python .cell-code}
pb.missing_vals_tbl(survey, missing=specs, as_heatmap=True)
```

*\[Rich HTML output --- view on the documentation site\]*

## Pre-built specs for common standards

You don't always have to define reasons by hand. [MissingSpec](../../reference/MissingSpec.md#pointblank.MissingSpec) provides factory methods for common
encodings, including CDISC/HL7 null flavors and SAS special missing values:

```{.python .cell-code}
cdisc = pb.MissingSpec.from_cdisc_null_flavors()
print("NASK ->", cdisc.reason_for("NASK"))   # not_asked
print("UNK  ->", cdisc.reason_for("UNK"))     # unknown
```

```
NASK -> not_asked
UNK  -> unknown
```

When metadata is imported from SPSS, Stata, or SAS files (see the *Metadata Import* section),
[`MetadataImport.missing_specs()`](../../reference/MetadataImport.md#pointblank.MetadataImport) auto-generates a `{column: MissingSpec}` mapping from the variables\' declared missing values, ready to pass straight to
[missing\_vals\_tbl()](../../reference/missing_vals_tbl.md#pointblank.missing_vals_tbl).

`<i class="callout-icon"></i>`{=html}

Note

The same [MissingSpec](../../reference/MissingSpec.md#pointblank.MissingSpec) objects power missingness-aware *validation*, not just reporting. You can
pass `missing=` to the `col_vals_*()` methods (to exclude sentinel values from a check) and use the
dedicated [`col_pct_missing()`](../../reference/Validate.col_pct_missing.md#pointblank.Validate.col_pct_missing),
[`col_missing_coded()`](../../reference/Validate.col_missing_coded.md#pointblank.Validate.col_missing_coded),
[`col_missing_only_coded()`](../../reference/Validate.col_missing_only_coded.md#pointblank.Validate.col_missing_only_coded), and
[`col_missing_consistent()`](../../reference/Validate.col_missing_consistent.md#pointblank.Validate.col_missing_consistent) validation steps. See the
*Validation Methods* article for details.
