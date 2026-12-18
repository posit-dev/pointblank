# Checking Synthetic Data

A check of synthetic bank customers against the real customers they were made from:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}The synthetic rows that copy a row of the seed:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl
import random

rng = random.Random(11)
plans = ["basic", "plus", "family", "business"]
products = ["card", "app", "statement", "transfer", "loan", "savings account", "overdraft", "PIN"]
problems = ["isn't working", "shows the wrong amount", "was blocked", "is taking too long"]
whens = ["since Monday", "since last week", "since this morning", "for a month", "again"]
asks = ["Can you help?", "Please call me back.", "What should I do?", "I'd like a refund."]


def customer():
    return {
        "age": rng.randint(18, 80),
        "plan": rng.choices(plans, [5, 3, 2, 1])[0],
        "monthly_spend": round(rng.lognormvariate(3.2, 0.5), 2),
        "message": (
            f"My {rng.choice(products)} {rng.choice(problems)} {rng.choice(whens)}. "
            f"{rng.choice(asks)}"
        ),
    }


# A generator that favors the basic plan, often leaves out the spend, and repeats itself
def synthetic_customer():
    return {
        "age": rng.randint(23, 80),
        "plan": rng.choices(plans, [8, 2, 1, 0])[0],
        "monthly_spend": round(rng.lognormvariate(3.2, 0.5), 2) if rng.random() > 0.15 else None,
        "message": (
            f"Hi, my {rng.choice(products[:3])} {rng.choice(problems[:2])}. {rng.choice(asks)}"
        ),
    }


seed = pl.DataFrame([customer() for _ in range(500)])

# It also memorized three customers of the seed (and gives one of them in capital letters)
memorized = [seed[[3, 41]], seed[[97]].with_columns(pl.col("message").str.to_uppercase())]
synthetic = pl.concat([pl.DataFrame([synthetic_customer() for _ in range(497)]), *memorized])

check = pb.check_synthetic(synthetic, seed, text="message")
```

```python
check.get_copies()
```

Preview of the Synthetic Data

*\[Rich HTML output --- view on the documentation site\]*
