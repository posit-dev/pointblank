# Datasets

Pointblank comes with a few datasets, so that there's always a table at hand to try a validation
on. The examples in this guide and in the reference use them. Each one loads with [load\_dataset()](../../reference/load_dataset.md#pointblank.load_dataset)
as a Polars DataFrame, a pandas DataFrame, or a DuckDB table, and each has something in it for a
validation to find: missing values, duplicate rows, outliers, or a run that went wrong.

[![small\_table](../../assets/dataset-figures/small-table.emblem.svg){.img-fluid width="132"}](#small_table)
[![game\_revenue](../../assets/dataset-figures/game-revenue.emblem.svg){.img-fluid width="132"}](#game_revenue)
[![nycflights](../../assets/dataset-figures/nycflights.emblem.svg){.img-fluid width="132"}](#nycflights)
[![global\_sales](../../assets/dataset-figures/global-sales.emblem.svg){.img-fluid width="132"}](#global_sales)
[![training\_runs](../../assets/dataset-figures/training-runs.emblem.svg){.img-fluid width="132"}](#training_runs)

Each dataset below has two figures: the data, and what a validation finds in it (the orange marks).
Click either one to see it larger, and to go through all of them.

```python
import pointblank as pb

pb.load_dataset(dataset="small_table")                     # Polars, the default
pb.load_dataset(dataset="small_table", tbl_type="pandas")  # pandas
pb.load_dataset(dataset="small_table", tbl_type="duckdb")  # DuckDB, through Ibis
```

# `small_table`

A table of 13 rows and 8 columns, small enough to see all at once: a date-time and a date, integer
columns `a` and `c`, a string ID `b`, a float `d`, a boolean `e`, and a category `f` (`low`, `mid`
or `high`). It's the table of the [Quickstart](quickstart.md) and of many of the reference's
examples.

```{.python .cell-code}
small_table = pb.load_dataset(dataset="small_table")

pb.preview(small_table, n_head=13, n_tail=0)
```

*\[Rich HTML output --- view on the documentation site\]*

Two values of `c` are missing, rows 9 and 10 are the same, and one value of `d` is far larger than
the others. These three steps find them:

```{.python .cell-code}
(
    pb.Validate(data=small_table, tbl_name="small_table")
    .col_vals_not_null(columns="c")
    .rows_distinct()
    .col_vals_not_outlier(columns="d")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

# `game_revenue`

2,000 purchases by 76 players of a mobile game, over 21 days of January 2015. Each row is one
purchase: an in-app purchase (`item_type` of `iap`) or the revenue from an ad that the player viewed
(`ad`). The columns have the player and the session (`player_id`, `session_id`, `session_start`,
`session_duration`), the purchase (`time`, `item_type`, `item_name`, `item_revenue`), and the
player's first day, how they found the game, and their country (`start_day`, `acquisition`,
`country`).

```{.python .cell-code}
game_revenue = pb.load_dataset(dataset="game_revenue")

pb.preview(game_revenue)
```

*\[Rich HTML output --- view on the documentation site\]*

An in-app purchase is worth \$10.49 at the median, and an ad 18 cents. A check that every purchase
is worth more than 10 cents fails 560 of them, and all of them are ads:

```{.python .cell-code}
(
    pb.Validate(data=game_revenue, tbl_name="game_revenue")
    .col_vals_gt(columns="item_revenue", value=0.10)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

# `nycflights`

All 336,776 flights out of New York City's three airports (EWR, JFK and LGA) in 2013, with 18
columns: the date (`year`, `month`, `day`), the scheduled and actual times of departure and arrival
and the delays (in minutes), the carrier, flight and tail number, the origin and destination, the
time in the air, the distance, and the scheduled hour and minute of departure. It's real data, and
it's the largest of the datasets.

```{.python .cell-code}
nycflights = pb.load_dataset(dataset="nycflights")

pb.preview(nycflights)
```

*\[Rich HTML output --- view on the documentation site\]*

A flight that was cancelled has no departure time, nor an arrival time, a delay, or a time in the
air. There are 8,255 of them, on 358 of the year's 365 days, and the most (472) on February 8,
the day of a blizzard:

```{.python .cell-code}
(
    pb.Validate(data=nycflights, tbl_name="nycflights")
    .col_vals_not_null(columns="dep_time")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Missing Values Reporting](../data-inspection/missing-vals-tbl.md) page shows where in
the table the missing values are.

# `global_sales`

50,000 orders from 2021 to 2023, in seven countries of three regions (North America, Europe, and
Asia Pacific). There are 20 columns: the product and its category, the customer and their segment,
where and when the order was placed (`region`, `country`, `city`, `timestamp`, and the `quarter`,
`month`, and `year`), the price, quantity, revenue, tax and total, and the order's status, the
customer's email, the payment method, and the sales channel.

```{.python .cell-code}
global_sales = pb.load_dataset(dataset="global_sales")

pb.preview(global_sales)
```

*\[Rich HTML output --- view on the documentation site\]*

Some orders have no product, customer, city or time (and with no time, no quarter, month or year
either). The missing values are scattered all through the table:

```{.python .cell-code}
(
    pb.Validate(data=global_sales, tbl_name="global_sales")
    .col_vals_not_null(columns=["product_id", "customer_id", "city", "timestamp"])
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

# `training_runs`

The metrics of four runs of a training job (`run_1` to `run_4`), logged every 10 steps for 2,000
steps: the `loss`, the gradient norm (`grad_norm`), the throughput (`tokens_per_sec`), and the
memory in use (`mem_gb`). The first three runs are alike, and `run_4` went wrong.

```{.python .cell-code}
training_runs = pb.load_dataset(dataset="training_runs")

pb.preview(training_runs)
```

*\[Rich HTML output --- view on the documentation site\]*

The gradient norm of `run_4` spikes at step 1200, its loss is NaN at step 1210, and from step 1590
on its loss is outside the range of the other three runs. It's slower, too. With the first three as
reference runs, these steps find the spike and the loss:

```{.python .cell-code}
import polars as pl

reference = [training_runs.filter(pl.col("run") == run) for run in ["run_1", "run_2", "run_3"]]
run_4 = training_runs.filter(pl.col("run") == "run_4")

(
    pb.Validate(data=run_4, tbl_name="run_4")
    .col_vals_within_runs(columns="loss", runs=reference, keys="step")
    .col_vals_not_outlier(columns="grad_norm", window=20, k=10)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Checking Training Runs](../table-comparison/checking-training-runs.md) page goes through
these runs in full, with a check of the throughput as well.
