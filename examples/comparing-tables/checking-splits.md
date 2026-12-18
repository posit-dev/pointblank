# Checking Train/Test Splits

A check of the splits of a dataset of support tickets, labeled by topic:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}The rows of the test split that are also in the training split:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl
import random

rng = random.Random(7)
products = ["kettle", "toaster", "blender", "lamp", "fan", "heater"]
problems = {
    "shipping": "hasn't arrived yet",
    "damaged": "arrived with a cracked lid",
    "billing": "was charged to my card twice",
    "returns": "needs to be sent back",
}


def tickets(first, n, weights, wait):
    topics = rng.choices(list(weights), list(weights.values()), k=n)
    return pl.DataFrame(
        {
            "text": [
                f"Order {order}: the {rng.choice(products)} I bought {problems[topic]}."
                for order, topic in enumerate(topics, start=first)
            ],
            "topic": topics,
            "wait_days": [round(rng.gammavariate(2, wait), 1) for _ in topics],
        }
    )


weights = {"shipping": 4, "damaged": 2, "billing": 2, "returns": 2}
train = tickets(1000, 1000, weights, wait=1.5)
valid = tickets(3000, 300, weights, wait=1.5)
test = tickets(4000, 300, {"shipping": 7, "damaged": 2, "billing": 1}, wait=3)

# Two tickets of the training split were copied into the test split, one of them reworded
copies = train[[5, 17]].with_columns(
    text=pl.Series([train["text"][5], train["text"][17].upper().replace(":", " -")])
)
test = pl.concat([test, copies])

check = pb.check_splits(
    train=train, valid=valid, test=test, columns="text", label="topic", near=True
)
```

```python
check.get_overlap("train", "test")
```

Preview of the Test Split

*\[Rich HTML output --- view on the documentation site\]*
