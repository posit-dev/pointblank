# Data Ablation

A validation tells you which rows of a table fail its checks. If the table is training data for a
model, the next question is whether those rows actually matter: does removing them make the model
better, worse, or no different? Data ablation answers that by experiment. The model is trained on
the full table and on versions of it with the failing rows removed, and each version is scored on
the same held-out data. Pointblank's [`Ablation`](../../reference/Ablation.md#pointblank.Ablation) class runs that experiment from an
interrogated validation and reports the effect of each step's rows.

Removing rows changes the model even when the rows were perfectly good, since there's less data to
learn from. So each version is also compared to a *control*, which removes the same number of rows
at random. A step whose rows are really a problem does better than its control, and a step whose
rows are good data does worse.

This article uses [scikit-learn](https://scikit-learn.org/) for the model, so you'll need it
installed (`pip install "pointblank[ml]"` installs it along with Pointblank) to run the examples.
An ablation doesn't depend on it: the model is just a function that you write.

# The Data and the Model

The `nycflights` dataset has a row for each flight that left New York City airports in 2013. We'll
train a model to predict a flight's `air_time` (in minutes) from its `distance` (in miles) and the
`month` and `hour` it left. Here we take 6,000 flights, keeping 2,000 of them aside as the held-out
data for scoring the model. The `origin` airport isn't used by the model, but we'll use it later to
look at groups of flights.

```{.python .cell-code}
import json

import polars as pl

flights = (
    pb.load_dataset(dataset="nycflights")
    .drop_nulls("air_time")
    .select("month", "hour", "origin", "distance", "air_time")
    .sample(n=6000, seed=23)
)

holdout = flights.tail(2000)
```

To know what the right answers are, we'll add two problems to the other 4,000 flights. One flight
in every 50 has its air time recorded in hours rather than minutes, and one in every 33 has a
missing distance recorded as `0`:

```{.python .cell-code}
train = (
    flights.head(4000)
    .with_row_index("row")
    .with_columns(
        air_time=pl.when(pl.col("row") % 50 == 7)
        .then(pl.col("air_time") / 60)
        .otherwise(pl.col("air_time")),
        distance=pl.when(pl.col("row") % 33 == 4)
        .then(0)
        .otherwise(pl.col("distance")),
    )
    .drop("row")
)

pb.preview(train)
```

*\[Rich HTML output --- view on the documentation site\]*

The validation of the training data has a check for each problem, plus a third one that looks
reasonable but isn't: it treats any flight longer than 2,500 miles as an error, though flights from
New York to San Francisco and Honolulu are longer than that.

```{.python .cell-code}
validation = (
    pb.Validate(data=train, tbl_name="flights_train")
    .col_vals_between(
        columns="air_time",
        left=20,
        right=700,
        brief="Air time is between 20 and 700 minutes",
    )
    .col_vals_gt(
        columns="distance",
        value=0,
        brief="Distance is greater than zero",
    )
    .col_vals_le(
        columns="distance",
        value=2500,
        brief="Distance is at most 2,500 miles",
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Each of the three steps has failing rows. The report says how many, but not whether removing them
would help the model.

# Writing the `evaluate` Function

An ablation needs a function that trains the model on a version of the training table and scores
it. Pointblank calls the function with the table as its first argument (the same type of table as
the validation's data, a Polars DataFrame here) and a `seed=` keyword. It returns the score, or a
dictionary of scores if there's more than one:

```{.python .cell-code}
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

features = ["month", "hour", "distance"]


def evaluate(train, *, seed):
    model = RandomForestRegressor(
        n_estimators=50, min_samples_leaf=5, random_state=seed, n_jobs=-1
    )
    model.fit(train.select(features).to_numpy(), train["air_time"].to_numpy())

    predicted = model.predict(holdout.select(features).to_numpy())
    actual = holdout["air_time"].to_numpy()

    return {
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted),
    }
```

There are a few things to keep in mind when writing this function:

* the held-out data is fixed: it's the yardstick for every version of the training table, so it's
  never ablated
* the function should give the same result each time it's called with the same table and seed, so
  use the seed for any randomness in training (here, the forest's `random_state=`)
* the function can also take a `variant=` keyword, which gets an
  [`AblationVariant`](../../reference/AblationVariant.md#pointblank.AblationVariant) describing the version of the table being evaluated (its
  id, the steps whose rows were removed, and the number of rows removed)

# Planning the Ablation

An [Ablation](../../reference/Ablation.md#pointblank.Ablation) is built in the same way as a validation: you add variants with its methods, and
nothing is evaluated until you call [`Ablation.run()`](../../reference/Ablation.run.md#pointblank.Ablation.run). The
[`Ablation.drop_each()`](../../reference/Ablation.drop_each.md#pointblank.Ablation.drop_each) method adds a variant for each step, removing the
rows that failed it, and [`Ablation.drop_all()`](../../reference/Ablation.drop_all.md#pointblank.Ablation.drop_all) adds one that removes the
rows that failed any step (the failing set from
[`Validate.get_sundered_data()`](../../reference/Validate.get_sundered_data.md#pointblank.Validate.get_sundered_data)).

The model is scored on the mean absolute error (`"mae"`), so lower is better. The
[`Ablation.plan()`](../../reference/Ablation.plan.md#pointblank.Ablation.plan) method shows what the run will do, without evaluating
anything:

```{.python .cell-code}
ablation = (
    pb.Ablation(
        validation,
        evaluate=evaluate,
        metric="mae",
        higher_is_better=False,
        label="Air time model",
    )
    .drop_each()
    .drop_all()
)

ablation.plan()
```

*\[Rich HTML output --- view on the documentation site\]*

Each version of the table, and each control, is evaluated `repeats=5` times by default, with the
seeds `0` to `4`. Variants that remove the same number of rows share a control, and a variant that
removes no rows isn't evaluated at all (the plan has a note saying so).

# Running the Ablation

The [`Ablation.run()`](../../reference/Ablation.run.md#pointblank.Ablation.run) method does the evaluations and returns the [Ablation](../../reference/Ablation.md#pointblank.Ablation), which
then shows its report:

```{.python .cell-code}
ablation.run()
```

*\[Rich HTML output --- view on the documentation site\]*

The report has a row for each variant. The **mae** column has the mean and standard deviation of
the metric over the repeats, and the change from the full table. The **Δ vs random** column is the
main result: the mean difference between the variant and its control, with its interval and a
verdict. A variant *helps* if it does better than its control, *hurts* if it does worse, and is
*inconclusive* if the difference could be down to chance.

Here, the results match what we know about the data:

* removing the flights with air times in hours (step 1) helps a lot, more than removing the same
  number of random flights
* removing the flights with a zero distance (step 2) makes no clear difference: the problem is real,
  but it doesn't measurably affect this model
* removing the flights longer than 2,500 miles (step 3) hurts: they're good data, and without them
  the model can't predict the long flights in the held-out data
* removing every failing row helps, but less than step 1 alone, because it includes the rows from
  step 3

Each version and its control are evaluated with the same seeds, and the differences are taken
between runs with the same seed. This pairing means that the variation from the seed itself (here,
the randomness in growing the forest) mostly cancels out.

# Comparing Other Combinations of Steps

The [`Ablation.drop_steps()`](../../reference/Ablation.drop_steps.md#pointblank.Ablation.drop_steps) method adds a variant that removes the rows
failing any of the steps you give it. Let's try the validation without its third step. Adding a
variant clears the results, so the ablation needs to be run again:

```{.python .cell-code}
ablation.drop_steps([1, 2], name="Without step 3").run()

ablation.get_tabular_report()
```

*\[Rich HTML output --- view on the documentation site\]*

The two checks that find real problems do about as well together as step 1 alone, and better than
all three steps. So the third step should be dropped from the cleaning process (or its limit
raised), even though it might still be a useful check to report on.

# Leaving One Step Out

A step's variant shows the effect of its rows on their own, but the steps of a validation are
used together, and their rows overlap. The
[`Ablation.drop_all_but_each()`](../../reference/Ablation.drop_all_but_each.md#pointblank.Ablation.drop_all_but_each) method asks what each step adds to
the others: for each step, it adds a variant that removes the rows failing every *other* step. The
difference between that variant and the one removing every step's rows is what the left-out step's
rows add on top of the rest:

```{.python .cell-code}
ablation.drop_all_but_each().run()
```

*\[Rich HTML output --- view on the documentation site\]*

These variants have a group of their own in the report, and their **Δ** is what the left-out
step's rows add, compared with removing as many random rows on top of the other steps\' rows. Step
1's rows help on top of the others and step 3's rows hurt, as they do on their own, while step 2's
rows make no clear difference either way. Leaving out step 3 removes the same rows as the
`"Without step 3"` variant, so that version of the table isn't evaluated again.

A step whose rows help on their own but add nothing on top of the other steps gets the verdict
*redundant*: the other steps already remove the rows that matter. Such a step can be dropped from
the cleaning without losing anything, even though its variant helps. None of the steps here is
redundant: step 2's rows make no clear difference on top of the others, but they make none on
their own either. The example of [`Ablation.drop_all_but_each()`](../../reference/Ablation.drop_all_but_each.md#pointblank.Ablation.drop_all_but_each)
has a step that is redundant.

# Removing Groups of Rows

The variants don't have to come from the steps. The
[`Ablation.drop_groups()`](../../reference/Ablation.drop_groups.md#pointblank.Ablation.drop_groups) method adds a variant for each value of a
column, removing the rows with that value. This shows whether some part of the data (a source, a
region, a period) is worse than the rest, which a validation can't always say. Here's an ablation
that removes the flights from each of the three airports:

```{.python .cell-code}
by_origin = (
    pb.Ablation(
        validation,
        evaluate=evaluate,
        metric="mae",
        higher_is_better=False,
        label="Air time model",
    )
    .drop_groups("origin")
    .run()
)

by_origin
```

*\[Rich HTML output --- view on the documentation site\]*

None of the airports\' flights help the model when they're removed, so none of them are a problem.
Removing the flights from Newark (`EWR`) hurts more than removing as many random flights, so they
seem to have something to teach the model that the flights from the other airports don't. The
`values=` parameter picks the groups to try, for a column with many distinct values.

# Sweeping a Threshold

A step's variant tests one setting of its check, but the setting itself is often the question: is
2,500 miles the right limit, or would a higher one do better? The
[`Ablation.sweep_step()`](../../reference/Ablation.sweep_step.md#pointblank.Ablation.sweep_step) method adds a variant for each of a list of values
of one of a step's parameters, each removing the rows that fail the step with that value. Here's
the limit of step 3 at four values:

```{.python .cell-code}
by_limit = (
    pb.Ablation(
        validation,
        evaluate=evaluate,
        metric="mae",
        higher_is_better=False,
        label="Air time model",
    )
    .sweep_step(3, "value", [1500, 2000, 2500, 3000])
    .run()
)

by_limit
```

*\[Rich HTML output --- view on the documentation site\]*

The variants of a sweep are a group of their own in the report, and below the table, a curve shows
the change from the full table at each value, with a dashed line for the controls (removing as many
random rows). The lower the limit, the more long flights are removed and the worse the model gets.
Even a limit of 3,000 miles, which only removes the seven flights to Honolulu, hurts. No limit
helps, so this check shouldn't be used to clean the data at all.

A check whose limit is a model's score is the same question: a score is a matter of degree, and
where to draw the line is a choice. A
[`Validate.col_vals_scored()`](../../reference/Validate.col_vals_scored.md#pointblank.Validate.col_vals_scored) step (see
[Scored Validation](../advanced-validation/scored-validation.md)) gives each row a score
and keeps the scores. The [`Ablation.sweep_score()`](../../reference/Ablation.sweep_score.md#pointblank.Ablation.sweep_score) method then removes
more and more of the rows with the highest (or lowest) scores, whatever the step's own bound. Here,
the score of a flight is the average speed implied by its distance and air time, which is far too
high for the flights with their air times in hours:

```{.python .cell-code}
def speed(batch):
    return [row["distance"] / (row["air_time"] / 60) for row in batch]


scored_validation = (
    pb.Validate(data=train, tbl_name="flights_train")
    .col_vals_scored(
        columns=["distance", "air_time"],
        scorer=speed,
        max_val=600,
        brief="Implied speed is at most 600 mph",
    )
    .interrogate()
)

by_speed = (
    pb.Ablation(
        scored_validation,
        evaluate=evaluate,
        metric="mae",
        higher_is_better=False,
        label="Air time model",
    )
    .sweep_score(1, quantiles=[0.01, 0.02, 0.03, 0.05, 0.1, 0.2])
    .run()
)

by_speed
```

*\[Rich HTML output --- view on the documentation site\]*

Each variant removes a share of the rows with the highest scores (the step has only a `max_val=`, so
it's the highest that are removed; `remove="lowest"` would remove the lowest instead). The curve is
lowest at 2%, which is the share of flights with their air times in hours: removing fewer leaves
some of them in, and removing more starts to remove good flights. By 20%, the sweep hurts. A sweep
can also use the values of a column of the table as the scores (`sweep_score("column_name")`), or
cutoffs on the scale of the scores rather than shares of the rows (`values=`).

# Injecting Defects

The variants so far remove rows that a check flags, which asks whether the flagged rows hurt the
model. The opposite question is just as useful: if a defect got into the data, how much would it
hurt? The [`Ablation.inject()`](../../reference/Ablation.inject.md#pointblank.Ablation.inject) method answers it by adding the defect to
clean rows (those that fail no step) and evaluating the corrupted table. The defect can be one of
four kinds:

* `"null"`: the values of a column are made missing
* `"shuffle"`: the values of a column are moved between rows, so each is a valid value in the
  wrong row
* `"truncate"`: text values are cut to half their length
* `"duplicate"`: rows are copied

or a function, which is applied to the values of a column. Here, the defect is the problem that
step 1 catches, air times in hours, made by a function that divides the air time by 60:

```{.python .cell-code}
injected = (
    pb.Ablation(
        validation,
        evaluate=evaluate,
        metric="mae",
        higher_is_better=False,
        label="Air time model",
    )
    .inject(lambda minutes: minutes / 60, step=1, name="hours", rates=[0.01, 0.02, 0.05, 0.1])
    .run()
)

injected
```

*\[Rich HTML output --- view on the documentation site\]*

Each rate is a share of the rows to corrupt, and each is a variant. The rows corrupted at a rate
include those at the lower rates, so the curve shows the same defect getting worse. Since no rows
are removed, there's no control: each variant is compared with the full table. Even 1% of the
flights in hours makes the error almost a minute larger, and the harm grows steadily with the share.

The `step=` says which step checks for the defect (and its column is the one corrupted, unless
`column=` says otherwise). The table must be a Polars, pandas, or PyArrow table, as the defect is
made in memory, and the injected rows are the same in every repeat (they're chosen from the
ablation's `seed=`).

# Suggesting Thresholds

A step's thresholds say how many failing rows are too many, but the right number depends on how
much the failures cost. With a curve like the one above, that can be worked out: the
[`Ablation.suggest_thresholds()`](../../reference/Ablation.suggest_thresholds.md#pointblank.Ablation.suggest_thresholds) method fits a line through the
harm of each injected defect against the share of rows that fail its step, and gives the share at
which the harm reaches a `tolerance=` (in the units of the metric):

```{.python .cell-code}
injected.suggest_thresholds(tolerance=1)
```

```
{1: Thresholds(warning=0.005, error=0.01, critical=None)}
```

If the model can lose at most a minute of mean absolute error, step 1 should give an error once
1% of its rows fail (with a warning at half that). The suggestions are dictionaries of
[`Thresholds`](../../reference/Thresholds.md#pointblank.Thresholds) by step, ready for the `thresholds=` of the steps. A step whose
defect doesn't clearly hurt the model, or that doesn't catch its defect (a shuffled distance, for
example, is still greater than zero), gets no suggestion, with a warning that says why.

# Sharing the Effect Among the Steps

Removing every step's rows has an effect, but the steps\' rows overlap and work together, so their
effects on their own don't add up to it. The *Shapley value* of a step is its fair share of the
whole effect: its average effect when it's added to every combination of the other steps. The
[`Ablation.shapley()`](../../reference/Ablation.shapley.md#pointblank.Ablation.shapley) method adds a variant for each combination that's
needed (reusing those already in the ablation), and the report shows a Shapley value for each step:

```{.python .cell-code}
shares = (
    pb.Ablation(
        validation,
        evaluate=evaluate,
        metric="mae",
        higher_is_better=False,
        label="Air time model",
    )
    .shapley()
    .run()
)

shares
```

*\[Rich HTML output --- view on the documentation site\]*

The Shapley values add up to the effect of removing the rows of every step, so each step gets a
share of the total (in the **mae** column). Step 1's rows bring the error down by more than the
whole cleaning does, and step 3's rows take back almost half of that, so the shares are above
100% and below zero. Step 2's share is close to nothing. The
[`Ablation.get_shapley()`](../../reference/Ablation.get_shapley.md#pointblank.Ablation.get_shapley) method gives the values as a table, with
their intervals and p-values for every metric.

With three steps, there are seven combinations to evaluate, and the values are exact. The number
of combinations doubles with each step, so with more steps than `permutations=` allows (by
default, those with at most 200 orders, or five steps), the values are estimated from that many
random orders of the steps instead, and the report says so.

# Getting the Results

The [`Ablation.get_effects()`](../../reference/Ablation.get_effects.md#pointblank.Ablation.get_effects) method returns the results as a table, with
a row for each variant and metric. Along with the differences from the controls, it has the
differences from the full table, the interval bounds, and the p-values:

```{.python .cell-code}
effects = ablation.get_effects()
mae = effects.filter(pl.col("metric") == "mae")

mae.select("name", "mean", "delta_vs_control", "p_adj_vs_control", "verdict")
```

*\[Rich HTML output --- view on the documentation site\]*

The verdicts are only given for the metric named in `metric=`, but the other metrics are evaluated
too. The report can show any of them:

```{.python .cell-code}
ablation.get_tabular_report(metric="r2")
```

*\[Rich HTML output --- view on the documentation site\]*

The R² tells the same story for steps 1 and 3, but it rates removing all the failing rows as worse
than removing random ones. That's because it's based on squared errors, so the large errors on the
long flights count for more. Metrics can disagree like this, so it's worth deciding on the metric
for the verdicts before running the ablation, rather than picking the one with the most favorable
result.

The [`Ablation.to_json()`](../../reference/Ablation.to_json.md#pointblank.Ablation.to_json) method (or [`Ablation.to_dict()`](../../reference/Ablation.to_dict.md#pointblank.Ablation.to_dict))
gives everything about the ablation: its settings, the variants, every evaluation's results, and
the effects. This is useful for keeping a record of the experiment alongside the model.

The [`Ablation.annotate()`](../../reference/Ablation.annotate.md#pointblank.Ablation.annotate) method puts the results where the checks are: it
adds a note to each step of the validation that has a variant, with its effect and verdict (and
what its rows add on top of the other steps, with
[`Ablation.drop_all_but_each()`](../../reference/Ablation.drop_all_but_each.md#pointblank.Ablation.drop_all_but_each)). The notes appear in the
validation's report:

```{.python .cell-code}
ablation.annotate()

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The validation can also be a newer one with the same steps (e.g., an interrogation of next month's
training data), passed as `annotate(validation=...)`.

The plan, the report, and the notes are written in the language of the validation (its `lang=`),
with the numbers formatted for its `locale=`. The plan and the report take `lang=` and `locale=`
arguments of their own, for another language (the briefs of the steps stay as they are):

```{.python .cell-code}
ablation.get_tabular_report(lang="de", locale="de-CH")
```

*\[Rich HTML output --- view on the documentation site\]*

# A Ready-Made `evaluate` Function

Many `evaluate` functions for tabular models are much the same: pick the features, encode them, fit
a model, and score it on the held-out data. The
[`ablation.sklearn_evaluator()`](../../reference/ablation.sklearn_evaluator.md#pointblank.ablation.sklearn_evaluator) function makes one from the
held-out data and the target. By default it fits a histogram-based gradient boosting model, which
handles missing values and string features, and scores it with `"r2"` for a regression (or
`"accuracy"` for classification). Any scikit-learn scorers can be used instead:

```{.python .cell-code}
evaluate_boosting = pb.ablation.sklearn_evaluator(
    holdout,
    target="air_time",
    features=["month", "hour", "distance"],
    scoring=["neg_mean_absolute_error", "r2"],
)

boosting = (
    pb.Ablation(
        validation,
        evaluate=evaluate_boosting,
        metric="neg_mean_absolute_error",
        label="Air time model (gradient boosting)",
    )
    .drop_each()
    .run()
)

boosting
```

*\[Rich HTML output --- view on the documentation site\]*

The scorers of scikit-learn are such that higher is better (which is why the mean absolute error
is negated), so the default `higher_is_better=True` is the right one here. With this model,
removing the flights with a zero distance helps too. Whether a problem in the data matters depends
on the model, which is why an ablation is worth running with the model that will be trained on the
data. Pass `estimator=` to use another model or pipeline: it's cloned for each evaluation, with its
`random_state` set to the seed.

Every value in this report has a standard deviation of `± 0.000`, since the gradient boosting model
gives the same result whatever its seed. Its repeats differ only in the controls, which remove a
new set of random rows each time. The repeats matter most with a model that's random itself, like
the random forest, whose results vary from seed to seed. Either way, the
[`Ablation.check_determinism()`](../../reference/Ablation.check_determinism.md#pointblank.Ablation.check_determinism) method (see below) checks that the
same seed gives the same result.

# Checking the Held-Out Data

The held-out data is the yardstick of every comparison, so a problem in it is a problem in all of
them: a model that's scored on bad data can be rewarded for learning the same mistakes. With
`holdout=`, the [Ablation](../../reference/Ablation.md#pointblank.Ablation) checks the held-out data with the same steps as the training table (it's
never ablated, only checked), and the plan and the report give the health score of each:

```{.python .cell-code}
checked = pb.Ablation(
    validation,
    evaluate=evaluate,
    metric="mae",
    higher_is_better=False,
    holdout=holdout,
).drop_each()

checked.plan()
```

*\[Rich HTML output --- view on the documentation site\]*

The full results are in the `holdout_validation` attribute, an interrogated validation of the
held-out data:

```{.python .cell-code}
checked.holdout_validation
```

*\[Rich HTML output --- view on the documentation site\]*

The held-out flights have no air times in hours and no zero distances, but they do have flights
longer than 2,500 miles. That's another sign that step 3 is a problem with the check rather than
with the data: the flights it fails are the ones the model is asked to predict. The health scores
are also in [`Ablation.to_dict()`](../../reference/Ablation.to_dict.md#pointblank.Ablation.to_dict) (with the results of each step) and in a
[data card](data-cards.md) made with the ablation. Any table that a validation takes can be the
holdout, including the path of a file.

# Running Larger Ablations

The ablations here make a few dozen evaluations, but with a model that takes minutes to train, a
run can take hours. A few things help with that.

Before a long run, it's worth checking that the `evaluate` function uses its seed for all of its
randomness, since the paired comparisons rely on it. The
[`Ablation.check_determinism()`](../../reference/Ablation.check_determinism.md#pointblank.Ablation.check_determinism) method evaluates the full table
twice with the same seed, and warns if the results differ:

```{.python .cell-code}
ablation.check_determinism()
```

```
True
```

The `max_workers=` parameter of [`Ablation.run()`](../../reference/Ablation.run.md#pointblank.Ablation.run) makes the evaluations in
parallel. They run in threads by default, which suits models that release Python's lock while they
train (most of those in compiled libraries do), and `executor="process"` runs them in separate
processes instead (this needs an `evaluate` function defined at the top level of a module). The
random forest here already uses every core with `n_jobs=-1`, so it wouldn't gain much.

The `cache=` parameter of [Ablation](../../reference/Ablation.md#pointblank.Ablation) keeps each evaluation's result in a directory, so that a run
that stops partway through (or a run with an added variant) only makes the evaluations it doesn't
already have. A result is found again only for the same data, the same rows removed, and the same
seed, so a change to the table gives new evaluations. A change to the model doesn't, since
Pointblank can't see inside the `evaluate` function, so give it an `evaluate_version=` that you
change along with the model:

```{.python .cell-code}
ablation = pb.Ablation(
    validation,
    evaluate=evaluate,
    metric="mae",
    higher_is_better=False,
    cache=".ablation-cache",
    evaluate_version="random forest, 50 trees",
).drop_each()

ablation.run(max_workers=4)
```

The report says how many of the evaluations came from the cache.

When the training pipeline loads the data itself (from a database, say, or a file that's too large
to copy for each version), `pass_as="row_index"` gives the `evaluate` function the list of the
numbers of the rows to keep (counting from `0`, in the order of the table) instead of the table.
A list can be sent to another process, so this also makes `executor="process"` work for any kind of
table:

```{.python .cell-code}
def evaluate_rows(rows, *, seed):
    return evaluate(train[rows], seed=seed)


pb.Ablation(
    validation,
    evaluate=evaluate_rows,
    metric="mae",
    higher_is_better=False,
    pass_as="row_index",
).drop_each().run()
```

With a list of rows, the defects of [`Ablation.inject()`](../../reference/Ablation.inject.md#pointblank.Ablation.inject) can't be passed on,
so they need the default `pass_as="table"`.

# Evaluating Somewhere Else

Sometimes the model can't be trained in the Python session that has the validation: it's trained on
a cluster, by another team, or in another language. The
[`Ablation.export()`](../../reference/Ablation.export.md#pointblank.Ablation.export) method writes every version of the training table that
a run would evaluate to a directory, as Parquet files, along with a `manifest.json` that lists each
evaluation (its version of the table, its file, and its seed) and a `results_template.csv` to fill
in. With `format="indices"`, it writes the row numbers that each version removes instead, for a
table that's too large to copy.

Here, the evaluations are made by reading the files back and calling the same `evaluate` function,
but any process that writes a row of metrics for each evaluation would do:

```{.python .cell-code}
import tempfile
from pathlib import Path

plan = pb.Ablation(
    validation, metric="mae", higher_is_better=False, repeats=3
).drop_each(steps=1)

directory = plan.export(Path(tempfile.mkdtemp()) / "air-time-ablation")

manifest = json.loads((directory / "manifest.json").read_text())

results = pl.DataFrame(
    [
        {
            "variant": run["variant"],
            "repeat": run["repeat"],
            "seed": run["seed"],
            **evaluate(pl.read_parquet(directory / run["file"]), seed=run["seed"]),
        }
        for run in manifest["runs"]
    ]
)

results.write_csv(directory / "results.csv")

plan.load_results(directory)
```

*\[Rich HTML output --- view on the documentation site\]*

The [`Ablation.load_results()`](../../reference/Ablation.load_results.md#pointblank.Ablation.load_results) method reads the results (from the
directory, a CSV file, or a table) and computes the effects, just as a run would. It checks that
there's a result for every evaluation, and, with the manifest, that the results are for the same
data and the same plan.

# Ablations in YAML

A validation written in YAML can have an `ablation:` block, with the settings of the [Ablation](../../reference/Ablation.md#pointblank.Ablation) and
its strategies (the methods that add variants). The `evaluate` function is given as the import path
of a function in a module:

```yaml
tbl: flights_train.parquet
tbl_name: flights_train
steps:
- col_vals_between:
    columns: air_time
    left: 20
    right: 700
- col_vals_gt:
    columns: distance
    value: 0
- col_vals_le:
    columns: distance
    value: 2500
ablation:
  evaluate: air_time_model:evaluate
  metric: mae
  higher_is_better: false
  label: Air time model
  strategies:
  - drop_each
  - drop_all_but_each
  - drop_groups:
      column: origin
```

The [`yaml_ablation()`](../../reference/yaml_ablation.md#pointblank.yaml_ablation) function interrogates the validation and returns the
[Ablation](../../reference/Ablation.md#pointblank.Ablation), ready to run. Importing the function runs Python code, so it's only done for a
configuration that you trust, with `allow_python=True`. Otherwise, the function can be passed in
directly with `evaluate=`, as it is here (along with the training table, in place of the file):

```{.python .cell-code}
config = """
tbl: flights_train.parquet
tbl_name: flights_train
steps:
- col_vals_between:
    columns: air_time
    left: 20
    right: 700
- col_vals_gt:
    columns: distance
    value: 0
- col_vals_le:
    columns: distance
    value: 2500
ablation:
  evaluate: air_time_model:evaluate
  metric: mae
  higher_is_better: false
  label: Air time model
  strategies:
  - drop_each
  - drop_all_but_each
  - drop_groups:
      column: origin
"""

pb.yaml_ablation(config, set_tbl=train, evaluate=evaluate).plan()
```

*\[Rich HTML output --- view on the documentation site\]*

The sweeps, [inject](../../reference/Ablation.inject.md#pointblank.Ablation.inject), and [shapley](../../reference/Ablation.shapley.md#pointblank.Ablation.shapley) are strategies too, with their arguments by name (e.g.,
`- sweep_step: {step: 3, param: value, values: [1500, 2000, 2500, 3000]}` or
`- inject: {corruption: "null", step: 2}`). In YAML, a defect must be one of the four kinds by
name, not a function. The `holdout:` is a data source like `tbl:` (e.g.,
`holdout: flights_holdout.parquet`), which `yaml_ablation(..., holdout=...)` can replace with a
table, as `set_tbl=` does for `tbl:`.

The block is ignored by [`yaml_interrogate()`](../../reference/yaml_interrogate.md#pointblank.yaml_interrogate), so the same file can be used
for validating the data, and [`yaml_to_python()`](../../reference/yaml_to_python.md#pointblank.yaml_to_python) writes out the equivalent
Python code, ablation included.

In a configuration that's [composed with Hydra](../yaml/hydra-composition.md), the block can be
written in the file or selected as an option of the `pointblank/ablation` group, which is a file
with a `# @package ablation` header. [`hydra_ablation()`](../../reference/hydra_ablation.md#pointblank.hydra_ablation) composes the
configuration and sets up the ablation, with the same `evaluate=`, `set_tbl=`, and `holdout=` as
[yaml\_ablation()](../../reference/yaml_ablation.md#pointblank.yaml_ablation). With several options in the group, the same validation can be measured in
different ways by changing the selection (e.g., `overrides=["pointblank/ablation=sweeps"]`).

# How the Comparisons Are Made

For each variant, the difference from its control is computed for each repeat, and the report shows
the mean of these differences with a paired *t*-interval (95% by default, set with
`conf_level=`). The p-values are adjusted for the number of variants with the Holm method, and the
verdicts use the adjusted p-values: a variant helps or hurts only if its adjusted p-value is below
`1 - conf_level`. You can turn off the adjustment with `adjust=None`. Injected defects remove no
rows, so they're always compared with the full table, and the Shapley values have intervals and
p-values of their own (from the values of each repeat), adjusted for the number of steps.

With fewer than three repeats, there's too little data for a useful interval, so the report gives
no verdicts (and [Ablation](../../reference/Ablation.md#pointblank.Ablation) warns about this). More repeats give narrower intervals, at the cost of
more evaluations.

The *t*-interval assumes that the differences are roughly normal, which a few outlying repeats (a
model that sometimes fails to converge, say) can make untrue. With `ci="bootstrap"`, the intervals
and p-values come from 4,000 resamples of the repeats instead: the interval has the middle 95% of
the resampled mean differences, and the p-value is the share of them on the other side of zero. The
bootstrap assumes nothing about the distribution of the differences, but it needs more repeats
(with fewer than 10, its intervals are too narrow, and [Ablation](../../reference/Ablation.md#pointblank.Ablation) warns about this). The resamples
are made from the `seed=`, so the results are the same each time.

A few other options are worth knowing about:

* `control=None` compares variants only to the full table, which saves evaluations but leaves the
  effect of removing *any* rows mixed in with the effect of removing these rows
* `control=pb.ablation.Stratified("origin")` (see [`ablation.Stratified`](../../reference/ablation.Stratified.md#pointblank.ablation.Stratified))
  draws the random rows of each control from each group in proportion to its size, so that a control
  doesn't take more rows from one group than another by chance (worth using when the groups matter to
  the model, like the classes of a classification target)
* `max_removed=` (by default `0.5`) sets the share of rows above which a variant gives a warning,
  since a version of the table missing most of its rows is a different dataset rather than an
  ablation of this one
* `duplicates=` and `duplicates_order_by=` say which copy of a duplicate row a
  [`Validate.rows_distinct()`](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) step should keep (by default the first one,
  as with [`Validate.get_row_flags()`](../../reference/Validate.get_row_flags.md#pointblank.Validate.get_row_flags)); see
  [Sundering Validated Data](sundering.md) for more on these

Only steps that check rows can be used in an ablation. Steps that check the table as a whole (like
[`Validate.col_exists()`](../../reference/Validate.col_exists.md#pointblank.Validate.col_exists)), inactive steps, and steps using a `pre=` function
that isn't marked with [`row_preserving()`](../../reference/row_preserving.md#pointblank.row_preserving) (or isn't a [`where()`](../../reference/where.md#pointblank.where)
filter) are left out, and the plan and report have a note for each step that couldn't be used.

# Conclusion

A validation can say which rows break its rules, but only an experiment can say whether those rows
hurt the model trained on them. An [Ablation](../../reference/Ablation.md#pointblank.Ablation) runs that experiment with controls, repeats, and
intervals, so you can find the checks that are worth enforcing, the ones that don't matter, the
ones that are redundant, the ones that remove good data, and where to set their limits. Injecting
defects shows how much a problem would cost (and gives thresholds to match), and Shapley values
share the effect of the whole cleaning fairly among the steps. It works with any model that you can
wrap in an `evaluate` function (or train elsewhere, with [export()](../../reference/Ablation.export.md#pointblank.Ablation.export) and
[load\_results()](../../reference/Ablation.load_results.md#pointblank.Ablation.load_results)), and with any validation whose steps check rows.
