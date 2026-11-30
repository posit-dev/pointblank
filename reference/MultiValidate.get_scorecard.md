# MultiValidate.get_scorecard()

Get a scorecard of the data quality dimensions, with how each one changed over the runs.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/multivalidate.py#L2261-L2391)

``` python
MultiValidate.get_scorecard(
    title=":default:",
    lang=None,
)
```

The scorecard has a row for each data quality dimension of the runs (like completeness or validity), with the score of the latest run, a small chart of the score over all the runs, and the change from the run before. It answers the questions a single run's scorecard (see [`Validate.get_scorecard()`](../reference/Validate.get_scorecard.md#pointblank.Validate.get_scorecard)) can't: is this score normal for the table, and did it just change?

Each row has:

- **dimension**: the dimension, as a badge in its color
- **score**: the dimension's score in the latest run (the share of its test units that passed), as a bar and a percentage, or an em dash if the latest run has no steps in the dimension
- **trend**: the score in each run that has the dimension, from the first run to the latest; the chart goes from 100% at the top down to the lowest score rounded down to a multiple of 10% (90% at the highest), so that a drop of a few points stands out
- **change**: the change in the score from the run before (of those with the dimension) to the latest run, in percentage points, in green for a rise and red for a drop (with both scores and their run numbers in the tooltip)
- **units**: the numbers of passing and of all test units of the dimension in the latest run

The runs are grouped by table (`tbl_name=` of [Validate](../reference/Validate.md#pointblank.Validate)), and the latest run of a table is its last in the order of the [MultiValidate](../reference/MultiValidate.md#pointblank.MultiValidate) object (as in the summary report of [`get_tabular_report()`](../reference/MultiValidate.get_tabular_report.md#pointblank.MultiValidate.get_tabular_report)). With one table, the header has the health score of its latest run. With several, each table has a group of rows, and its label has that health score.

## Parameters

`title: str | None = ":default:"`  
The title of the scorecard. The default, `":default:"`, gives a title in the language of the scorecard, with the name of the table if all runs have the same one. Use `":tbl_name:"` for just the name of the table, `":none:"` (or `None`) for no title, or provide your own text (which can have Markdown).

`lang: str | None = None`  
The language of the scorecard, as a two-letter code (e.g., `"fr"`). By default, it's the language of the first run.

## Returns

`GT`  
A GT table (from the Great Tables package), which can be styled further or saved like any other.

## Raises

`ValueError`  
If there are no runs, or if `lang=` isn't a supported language.

## Examples

Here's a week of nightly runs of a validation of an `orders` table, with a check for missing emails (completeness), a check that the amounts are positive (validity), and a check for duplicate rows (uniqueness). On the last night, some of the amounts are negative:

``` python
import pointblank as pb
import polars as pl

def orders_on(night, n_missing, n_negative):
    orders = pl.DataFrame(
        {
            "id": range(1000),
            "email": [None] * n_missing + ["a@example.com"] * (1000 - n_missing),
            "amount": [-1.0] * n_negative + [20.0] * (1000 - n_negative),
        }
    )
    return (
        pb.Validate(data=orders, tbl_name="orders", label=f"Night {night}")
        .col_vals_not_null(columns="email")
        .col_vals_gt(columns="amount", value=0)
        .rows_distinct()
        .interrogate()
    )

missing = [10, 12, 9, 11, 10, 13, 12]
negative = [2, 1, 3, 2, 2, 1, 59]

multi = pb.MultiValidate(
    *[orders_on(night, m, n) for night, (m, n) in enumerate(zip(missing, negative), start=1)]
)
```

Its scorecard has a row for each of the three dimensions:

``` python
multi.get_scorecard()
```

| Dimension Scores -- `orders` |  |  |  |  |
|----|----|----|----|----|
| Health Score: 97.63%2026-11-23 02:00:00 UTC - 2026-11-29 02:00:00 UTC |  |  |  |  |
| DIMENSION | SCORE | TREND | CHANGE | UNITS |
| Completeness | 98.8% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDYuMiAxOC43LDYuNiAzMy4zLDYuMCA0OC4wLDYuNCA2Mi43LDYuMiA3Ny4zLDYuOSA5Mi4wLDYuNiIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjQjBCMEIwIiBzdHJva2Utd2lkdGg9IjEuMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PC9wb2x5bGluZT48Y2lyY2xlIGN4PSI0LjAiIGN5PSI2LjIiIHI9IjIuNCIgZmlsbD0iIzNDNkU5QSIgc3Ryb2tlPSIjM0M2RTlBIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iMTguNyIgY3k9IjYuNiIgcj0iMi40IiBmaWxsPSIjM0M2RTlBIiBzdHJva2U9IiMzQzZFOUEiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSIzMy4zIiBjeT0iNi4wIiByPSIyLjQiIGZpbGw9IiMzQzZFOUEiIHN0cm9rZT0iIzNDNkU5QSIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjQ4LjAiIGN5PSI2LjQiIHI9IjIuNCIgZmlsbD0iIzNDNkU5QSIgc3Ryb2tlPSIjM0M2RTlBIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iNjIuNyIgY3k9IjYuMiIgcj0iMi40IiBmaWxsPSIjM0M2RTlBIiBzdHJva2U9IiMzQzZFOUEiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSI3Ny4zIiBjeT0iNi45IiByPSIyLjQiIGZpbGw9IiMzQzZFOUEiIHN0cm9rZT0iIzNDNkU5QSIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjkyLjAiIGN5PSI2LjYiIHI9IjIuNCIgZmlsbD0iIzNDNkU5QSIgc3Ryb2tlPSIjM0M2RTlBIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PC9zdmc+) | ▲ 0.1 | 988 / 1000 |
| Validity | 94.1% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDQuNCAxOC43LDQuMiAzMy4zLDQuNyA0OC4wLDQuNCA2Mi43LDQuNCA3Ny4zLDQuMiA5Mi4wLDE3LjAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iI0IwQjBCMCIgc3Ryb2tlLXdpZHRoPSIxLjIiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjwvcG9seWxpbmU+PGNpcmNsZSBjeD0iNC4wIiBjeT0iNC40IiByPSIyLjQiIGZpbGw9IiM0RTlBNkIiIHN0cm9rZT0iIzRFOUE2QiIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjE4LjciIGN5PSI0LjIiIHI9IjIuNCIgZmlsbD0iIzRFOUE2QiIgc3Ryb2tlPSIjNEU5QTZCIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iMzMuMyIgY3k9IjQuNyIgcj0iMi40IiBmaWxsPSIjNEU5QTZCIiBzdHJva2U9IiM0RTlBNkIiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSI0OC4wIiBjeT0iNC40IiByPSIyLjQiIGZpbGw9IiM0RTlBNkIiIHN0cm9rZT0iIzRFOUE2QiIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjYyLjciIGN5PSI0LjQiIHI9IjIuNCIgZmlsbD0iIzRFOUE2QiIgc3Ryb2tlPSIjNEU5QTZCIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iNzcuMyIgY3k9IjQuMiIgcj0iMi40IiBmaWxsPSIjNEU5QTZCIiBzdHJva2U9IiM0RTlBNkIiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSI5Mi4wIiBjeT0iMTcuMCIgcj0iMi40IiBmaWxsPSIjNEU5QTZCIiBzdHJva2U9IiM0RTlBNkIiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48L3N2Zz4=) | ▼ 5.8 | 941 / 1000 |
| Uniqueness | 100% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDQuMCAxOC43LDQuMCAzMy4zLDQuMCA0OC4wLDQuMCA2Mi43LDQuMCA3Ny4zLDQuMCA5Mi4wLDQuMCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjQjBCMEIwIiBzdHJva2Utd2lkdGg9IjEuMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PC9wb2x5bGluZT48Y2lyY2xlIGN4PSI0LjAiIGN5PSI0LjAiIHI9IjIuNCIgZmlsbD0iIzhFNkZCNSIgc3Ryb2tlPSIjOEU2RkI1IiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iMTguNyIgY3k9IjQuMCIgcj0iMi40IiBmaWxsPSIjOEU2RkI1IiBzdHJva2U9IiM4RTZGQjUiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSIzMy4zIiBjeT0iNC4wIiByPSIyLjQiIGZpbGw9IiM4RTZGQjUiIHN0cm9rZT0iIzhFNkZCNSIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjQ4LjAiIGN5PSI0LjAiIHI9IjIuNCIgZmlsbD0iIzhFNkZCNSIgc3Ryb2tlPSIjOEU2RkI1IiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iNjIuNyIgY3k9IjQuMCIgcj0iMi40IiBmaWxsPSIjOEU2RkI1IiBzdHJva2U9IiM4RTZGQjUiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSI3Ny4zIiBjeT0iNC4wIiByPSIyLjQiIGZpbGw9IiM4RTZGQjUiIHN0cm9rZT0iIzhFNkZCNSIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjkyLjAiIGN5PSI0LjAiIHI9IjIuNCIgZmlsbD0iIzhFNkZCNSIgc3Ryb2tlPSIjOEU2RkI1IiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PC9zdmc+) | = | 1000 / 1000 |

Validity was about 99.8% every night, and fell by 5.8 points on the last one, which the trend and the change show at a glance. Completeness moved by a fraction of a point, as it does from night to night. The same scores are in [`get_dimension_scores(by="run")`](../reference/MultiValidate.get_dimension_scores.md#pointblank.MultiValidate.get_dimension_scores) and in `get_dataframe(shape="dimensions")`, for a chart or a dashboard of your own.

## See Also

[get_dimension_scores()](../reference/MultiValidate.get_dimension_scores.md#pointblank.MultiValidate.get_dimension_scores)  
Get the scores of the dimensions, by run or table.

[get_scorecard()](../reference/Validate.get_scorecard.md#pointblank.Validate.get_scorecard)  
Get a scorecard of the dimensions of a single run.
