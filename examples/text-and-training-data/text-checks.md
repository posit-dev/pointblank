# Text Checks

Validation of product reviews before they go into a training set:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 3*, which finds an email address:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl

reviews = pl.DataFrame(
    {
        "review_id": list(range(1, 9)),
        "text": [
            "The kettle boils quickly and the handle stays cool, so it is easy to use every day.",
            "Great!!!",
            "This toaster browns the bread evenly, but the crumb tray is hard to pull out.",
            "La bouilloire est rapide et silencieuse, et le prix est correct pour la qualité.",
            "Email sam.lee@example.com for my notes: the blender is loud but strong, and crushes ice.",
            "#deal #kettle #sale #cheap #best #buy #now #free #shipping #today",
            "The lamp arrived late and the box was damaged, so call me on 555-201-4477 please.",
            "The fan is quiet at night and the timer is useful, though the remote is small.",
        ],
    }
)


# A guess at the language, from a few common words (a stand-in for a model like `langid`)
def guess_language(text):
    words = set(text.lower().split())
    english = len(words & {"the", "and", "is", "it", "but", "so", "to", "for", "at", "my"})
    french = len(words & {"le", "la", "et", "est", "pour", "les", "un", "une"})
    if english + french == 0:
        return {"en": 0.5, "fr": 0.5}
    return {"en": english / (english + french), "fr": french / (english + french)}


validation = (
    pb.Validate(data=reviews, tbl_name="reviews", label="Product reviews")
    .col_vals_in_language(                               # STEP 1: in English
        columns="text", expected="en", backend=guess_language
    )
    .col_vals_token_len(                                 # STEP 2: 5 to 40 words
        columns="text", tokenizer="whitespace", min_val=5, max_val=40
    )
    .col_vals_no_pii(columns="text")                     # STEPS 3-5: no emails, phones, cards
    .col_vals_text_quality(columns="text", min_words=5)  # STEPS 6-13: web-text quality filters
    .interrogate()
)
```

```python
validation.get_step_report(i=3)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
