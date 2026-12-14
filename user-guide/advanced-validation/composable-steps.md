# Composable Steps

When validation logic grows beyond a handful of checks, you often want to **reuse** groups of steps
across datasets and **compose** them into larger plans. Pointblank provides two complementary tools
for this:

* **[Step](../../reference/Step.md#pointblank.Step)** (singular): a declarative data object used inside [Contract](../../reference/Contract.md#pointblank.Contract) definitions
* **[Steps](../../reference/Steps.md#pointblank.Steps)** (plural): a fluent builder that collects validation steps for use in any
  [Validate](../../reference/Validate.md#pointblank.Validate) plan

This page focuses on [Steps](../../reference/Steps.md#pointblank.Steps) and the [Validate.add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) method, which together let you define
portable step libraries and compose them into readable, top-to-bottom validation plans.

# The Problem

Without composable steps, reusing validation logic means writing helper functions:

```python
def add_completeness_checks(v):
    return v.col_vals_not_null(columns=["order_id", "email"])

def add_range_checks(v):
    return v.col_vals_ge(columns="amount", value=0)

validation = (
    add_range_checks(add_completeness_checks(
        pb.Validate(data=orders)
    ))
    .interrogate()
)
```

This works but reads *inside-out*. With more than two or three groups, the nesting becomes hard to
follow. The step definitions are also coupled to whichever [Validate](../../reference/Validate.md#pointblank.Validate) object they happen to be
called on.

# Building Step Libraries with `Steps`

The [Steps](../../reference/Steps.md#pointblank.Steps) class lets you record validation steps without binding them to data, thresholds, or any
other [Validate](../../reference/Validate.md#pointblank.Validate) configuration. You use the same method names and parameters you already know from
[Validate](../../reference/Validate.md#pointblank.Validate) ([col\_vals\_gt()](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt), [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null),
[col\_vals\_regex()](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex), etc.), but instead of running the checks, [Steps](../../reference/Steps.md#pointblank.Steps) stores
them for later use.

The key benefit is **portability**: a [Steps](../../reference/Steps.md#pointblank.Steps) object can live in a shared Python module and be
imported into any number of validation pipelines. The step definitions stay the same and only the
data and configuration change at the point of use.

```{.python .cell-code}
import pointblank as pb
import polars as pl

completeness = (
    pb.Steps()
    .col_vals_not_null(columns="order_id")
    .col_vals_not_null(columns="email")
)

positive_amounts = (
    pb.Steps()
    .col_vals_ge(columns="amount", value=0)
    .col_vals_gt(columns="total", value=0)
)

format_checks = (
    pb.Steps()
    .col_vals_regex(columns="email", pattern=r".+@.+\..+")
)
```

Each [Steps](../../reference/Steps.md#pointblank.Steps) object above is a self-contained recipe. You can inspect one to see what it contains:

```{.python .cell-code}
print(completeness)
```

```
Steps(2 steps)
  1. col_vals_not_null(columns='order_id')
  2. col_vals_not_null(columns='email')
```

```{.python .cell-code}
print(f"Number of steps: {len(completeness)}")
```

```
Number of steps: 2
```

In a Jupyter notebook or other rich-display environment, [Steps](../../reference/Steps.md#pointblank.Steps) renders as an HTML summary table.

# Composing Plans with `add_steps()`

The [add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) method on [Validate](../../reference/Validate.md#pointblank.Validate) accepts one or more [Steps](../../reference/Steps.md#pointblank.Steps) objects and appends their
recorded steps to the validation plan:

```{.python .cell-code}
orders = pl.DataFrame(
    {
        "order_id": ["ORD-001", "ORD-002", "ORD-003"],
        "email": ["alice@example.com", "bob@corp.io", "charlie@mail.org"],
        "amount": [29.99, 149.50, 9.99],
        "total": [34.99, 155.00, 14.99],
    }
)

(
    pb.Validate(data=orders, label="Order quality")
    .add_steps(completeness, positive_amounts, format_checks)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Because [add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) returns the [Validate](../../reference/Validate.md#pointblank.Validate) object, it chains naturally and reads top-to-bottom.

You can also mix [add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) calls with regular validation method calls. This is useful when a
pipeline needs a shared library of checks plus a few ad-hoc rules specific to that dataset:

```{.python .cell-code}
(
    pb.Validate(data=orders, label="Orders (extended)")
    .add_steps(completeness)
    .col_vals_lt(columns="amount", value=500)
    .add_steps(format_checks)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

## Passing Multiple Sources

The [add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) method accepts any number of positional arguments. Each can be a [Steps](../../reference/Steps.md#pointblank.Steps) object or
even a [Validate](../../reference/Validate.md#pointblank.Validate) object (more on that [below](#importing-steps-from-a-validate-object)). All steps
are appended in order:

```{.python .cell-code}
all_checks = (
    pb.Validate(data=orders)
    .add_steps(completeness, positive_amounts, format_checks)
)

print(f"Total validation steps: {len(all_checks.validation_info)}")
```

```
Total validation steps: 5
```

# Selectors and Multi-Column Expansion

One of the strengths of [Steps](../../reference/Steps.md#pointblank.Steps) is that step definitions are not locked to specific columns at
definition time. When a step uses a column selector like [starts\_with()](../../reference/starts_with.md#pointblank.starts_with) or a multi-column list,
the columns are resolved when [add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) applies them to the [Validate](../../reference/Validate.md#pointblank.Validate) plan, not when the
[Steps](../../reference/Steps.md#pointblank.Steps) object is created. This means the same step library can validate tables with different
schemas as long as they follow a common naming convention.

```{.python .cell-code}
products = pl.DataFrame(
    {
        "product_id": ["P1", "P2", "P3"],
        "amt_price": [19.99, 49.99, 9.99],
        "amt_tax": [1.60, 4.00, 0.80],
        "amt_total": [21.59, 53.99, 10.79],
    }
)

# Column selectors resolve at add_steps() time against the target data
price_checks = (
    pb.Steps()
    .col_vals_gt(columns=pb.starts_with("amt_"), value=0)
)

(
    pb.Validate(data=products)
    .add_steps(price_checks)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The selector `starts_with("amt_")` is recorded verbatim in the [Steps](../../reference/Steps.md#pointblank.Steps) object and resolved when the
steps are applied to the [Validate](../../reference/Validate.md#pointblank.Validate) plan. This means the same [Steps](../../reference/Steps.md#pointblank.Steps) object adapts to tables
with different numbers of matching columns.

# Overrides in `add_steps()`

A shared step library represents a general-purpose set of checks, but individual pipelines often
need to tweak how those checks are applied: tighter thresholds in production, certain checks
disabled during development, or column names that differ across teams. Rather than creating a
separate [Steps](../../reference/Steps.md#pointblank.Steps) object for every variation, [add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) supports keyword arguments that modify
the imported steps at the point of use, without changing the original [Steps](../../reference/Steps.md#pointblank.Steps) object.

## Conditional Inclusion with `active=`

Add steps only when a condition is met, keeping the chain flat instead of wrapping in `if` blocks:

```{.python .cell-code}
is_production = True

strict_checks = (
    pb.Steps()
    .col_vals_gt(columns="total", value=0)
    .col_vals_lt(columns="total", value=10_000)
)

(
    pb.Validate(data=orders)
    .add_steps(completeness)
    .add_steps(strict_checks, active=is_production)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

When `active=False`, the steps are still added to the plan (so they appear in the report) but they
are not executed during interrogation.

## Threshold Override with `thresholds=`

Different groups of checks often warrant different levels of strictness. Completeness checks might
need a very low failure tolerance (even 1% missing IDs is a problem), while range checks can
tolerate slightly more variance. The `thresholds=` parameter lets you set per-group thresholds
without modifying the shared step library:

```{.python .cell-code}
(
    pb.Validate(data=orders, thresholds=pb.Thresholds(warning=0.05))
    .add_steps(completeness, thresholds=pb.Thresholds(warning=0.01))
    .add_steps(positive_amounts)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Here, the completeness checks use a stricter 1% warning threshold while the amount checks inherit
the 5% global threshold.

## Step Filtering with `exclude=`

Sometimes a shared library is *almost* right for a particular pipeline, but one or two checks don't
apply. Rather than forking the library, you can exclude specific steps at import time. This keeps
the shared definition as the single source of truth while giving individual pipelines the
flexibility to opt out of checks that aren't relevant.

You can exclude by method name (a string, which removes all steps using that method) or by 1-based
step index (an integer, which removes only the step at that position):

```{.python .cell-code}
full_checks = (
    pb.Steps()
    .col_vals_not_null(columns="order_id")
    .col_vals_not_null(columns="email")
    .col_vals_regex(columns="email", pattern=r".+@.+\..+")
)

# Exclude the regex check by method name
(
    pb.Validate(data=orders)
    .add_steps(full_checks, exclude=["col_vals_regex"])
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

```{.python .cell-code}
# Or exclude the second step by index
(
    pb.Validate(data=orders)
    .add_steps(full_checks, exclude=[2])
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Excluding by method name removes *all* steps with that method name from the source. Excluding by
index removes only the step at that position (1-based) within the source. A name that isn't a
validation method, or a position past the end of every source, is an error, so a misspelled
exclusion doesn't go unnoticed.

## Column Remapping with `columns_map=`

In practice, teams often have tables that contain the same kind of data but use different column
names. A finance team might call it `amount` while the warehouse table uses `txn_amount`. Rather
than maintaining separate step libraries for each naming convention, `columns_map=` lets you remap
column names at import time:

```{.python .cell-code}
# Steps written for one naming convention
amount_checks = (
    pb.Steps()
    .col_vals_ge(columns="amount", value=0)
    .col_vals_lt(columns="amount", value=100_000)
)

# Table uses a different column name
transactions = pl.DataFrame(
    {
        "txn_id": ["T1", "T2"],
        "txn_amount": [50.00, 75.00],
    }
)

(
    pb.Validate(data=transactions)
    .add_steps(amount_checks, columns_map={"amount": "txn_amount"})
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The remapping applies to the columns of the table wherever a step names them: `columns=`,
`column=`, `columns_subset=`, `order_by=`, and `segments=`, and a column given with [col()](../../reference/col.md#pointblank.col) in
`value=`, `left=`, or `right=` (a column-to-column comparison). Column selectors (like
[starts\_with()](../../reference/starts_with.md#pointblank.starts_with)) pass through unchanged since they resolve dynamically against the target table.
The arguments of `tbl_match()` and `tbl_reconcile()` are also left as they are, since they name the
columns of the other table too.

# Importing Steps from a `Validate` Object

You don't always start from a [Steps](../../reference/Steps.md#pointblank.Steps) object. Sometimes you already have a [Validate](../../reference/Validate.md#pointblank.Validate) object with
steps defined on it, perhaps loaded from a YAML file with `Validate.from_yaml()`, generated from a
prompt with [Validate.from\_prompt()](../../reference/Validate.from_prompt.md#pointblank.Validate.from_prompt), or simply built up in another part of your codebase. Rather
than re-expressing those steps from scratch, you can pass the [Validate](../../reference/Validate.md#pointblank.Validate) object directly to
[add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) and its step definitions will be extracted and applied:

```{.python .cell-code}
existing_plan = (
    pb.Validate(data=orders)
    .col_vals_not_null(columns="order_id")
    .col_vals_gt(columns="amount", value=0)
)

(
    pb.Validate(data=orders)
    .add_steps(existing_plan)
    .col_vals_regex(columns="email", pattern=r".+@.+\..+")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

When a [Validate](../../reference/Validate.md#pointblank.Validate) object is passed as a step source, [add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) extracts its step definitions and
applies them. The data, thresholds, and metadata from the source [Validate](../../reference/Validate.md#pointblank.Validate) are *not* carried over,
only the step recipes.

`<i class="callout-icon"></i>`{=html}

Note

When a [Validate](../../reference/Validate.md#pointblank.Validate) object used multi-column lists (e.g., `columns=["id", "name"]`), those columns
were already expanded into separate internal entries. The extracted steps will be individual
single-column steps, not the original grouped call.

# `Steps` vs. `Step`: When to Use Which

Pointblank has two similarly named classes that serve different purposes:

|                       | [Step](../../reference/Step.md#pointblank.Step) | [Steps](../../reference/Steps.md#pointblank.Steps)                                                |
| --------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| **What it is**        | A single step as a data object                  | A builder that collects multiple steps                                                            |
| **How you create it** | `pb.Step("col_vals_gt", columns="x", value=0)`  | `pb.Steps().col_vals_gt(columns="x", value=0)`                                                    |
| **Primary use**       | Inside `Contract(steps=[...])`                  | With [Validate.add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) |
| **API style**         | Declarative (method name as string)             | Fluent (same methods as [Validate](../../reference/Validate.md#pointblank.Validate))              |
| **Composition**       | List concatenation: `steps_a + steps_b`         | Chaining: `.add_steps(a).add_steps(b)`                                                            |

**Use [Step](../../reference/Step.md#pointblank.Step)** when you're defining data contracts. Contracts are declarative specifications that
serialize to YAML and represent a fixed agreement about data quality.

**Use [Steps](../../reference/Steps.md#pointblank.Steps)** when you're building reusable validation logic for [Validate](../../reference/Validate.md#pointblank.Validate) workflows. The fluent
API gives you autocomplete, type checking, and the same familiar syntax as writing steps directly on
[Validate](../../reference/Validate.md#pointblank.Validate).

Both ultimately produce the same validation steps when applied to data. You can even initialize a
[Steps](../../reference/Steps.md#pointblank.Steps) object from a list of [Step](../../reference/Step.md#pointblank.Step) objects:

```{.python .cell-code}
step_list = [
    pb.Step("col_vals_not_null", columns="order_id"),
    pb.Step("col_vals_gt", columns="amount", value=0),
]

s = pb.Steps(steps=step_list)
print(s)
```

```
Steps(2 steps)
  1. col_vals_not_null(columns='order_id')
  2. col_vals_gt(columns='amount', value=0)
```

# Putting It All Together

Imagine you're a data platform team maintaining validation rules for an order-processing pipeline.
You have shared step libraries for common concerns (completeness, format, range), and each pipeline
applies them with environment-specific configuration. Here's how that looks in practice:

```{.python .cell-code}
# --- Shared step libraries (defined once, imported anywhere) ---

completeness_lib = (
    pb.Steps()
    .col_vals_not_null(columns="order_id")
    .col_vals_not_null(columns="email")
    .col_vals_not_null(columns="amount")
)

format_lib = (
    pb.Steps()
    .col_vals_regex(columns="email", pattern=r".+@.+\..+")
)

range_lib = (
    pb.Steps()
    .col_vals_ge(columns="amount", value=0)
    .col_vals_lt(columns="amount", value=100_000)
)

# --- Pipeline-specific configuration ---

is_production = True
strict_thresholds = pb.Thresholds(warning=0.01, error=0.05)

orders = pl.DataFrame(
    {
        "order_id": ["ORD-001", "ORD-002", "ORD-003", "ORD-004"],
        "email": ["alice@example.com", "bob@corp.io", "charlie@mail.org", "dave@startup.co"],
        "amount": [29.99, 149.50, 9.99, 75.00],
        "total": [34.99, 155.00, 14.99, 80.00],
    }
)

(
    pb.Validate(data=orders, label="Order validation (production)")
    .add_steps(completeness_lib, thresholds=strict_thresholds)
    .add_steps(format_lib)
    .add_steps(range_lib, active=is_production)
    .rows_distinct(columns_subset=["order_id"])
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The validation plan reads as a sequence of concerns: completeness first (with strict thresholds),
then format checks, then range checks (only in production), and finally a uniqueness check added
directly. Each step library can be version-controlled, tested independently, and easily shared.

# Conclusion

The [`Steps`](../../reference/Steps.md#pointblank.Steps) class and
[`Validate.add_steps()`](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) method bring composability to Pointblank's
validation workflows. By separating step *definitions* from step *execution*, you can build reusable
rule libraries that stay portable across datasets, teams, and environments. The override parameters
(`active=`, `thresholds=`, `exclude=`, and `columns_map=`) give each pipeline the flexibility to
tailor shared checks without forking the underlying library.

For a complementary approach to reusable validation rules, see
[Data Contracts](../contracts-and-pipelines/contracts.md), which define expectations as
declarative, serializable specifications using the [`Step`](../../reference/Step.md#pointblank.Step) class. Both
approaches produce the same validation steps at interrogation time. Choose [Steps](../../reference/Steps.md#pointblank.Steps) for fluent,
code-first composition and [Contract](../../reference/Contract.md#pointblank.Contract) for declarative, YAML-friendly definitions.
