# Chat Datasets

Validation of support conversations that will be used to fine-tune a chat model:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 2*, with the problem found in each conversation:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl


def chat(*turns):
    return [{"role": role, "content": content} for role, content in turns]


system = ("system", "You are the support assistant of a kettle maker. Be brief.")

conversations = pl.DataFrame(
    {
        "conversation_id": list(range(1, 9)),
        "messages": [
            chat(
                system,
                ("user", "My kettle won't turn on."),
                ("assistant", "Check that the base is plugged in and the lid is shut."),
            ),
            chat(
                ("user", "How do I descale it?"),
                ("assistant", "Boil a mix of water and vinegar, then rinse it twice."),
            ),
            chat(
                ("user", "Is the kettle dishwasher safe?"),
                ("user", "Hello?"),
                ("assistant", "No, wipe it with a damp cloth instead."),
            ),
            chat(
                system,
                ("user", "Where is my order?"),
                ("agent", "It ships tomorrow."),
            ),
            chat(
                ("user", "Can I return it?"),
                ("assistant", ""),
            ),
            chat(
                ("user", "What is the warranty?"),
                system,
                ("assistant", "Two years, from the date of purchase."),
            ),
            chat(
                ("user", "The lid is stuck."),
                ("assistant", "Press the button on the handle firmly."),
                ("user", "It still won't open."),
            ),
            chat(
                system,
                ("user", "Tell me everything about the kettle."),
                (
                    "assistant",
                    "It holds 1.7 litres and boils in about three minutes. It has a filter "
                    "for limescale, a light that shows when it's on, a lid that opens with a "
                    "button, a base that turns all the way around, and it switches itself off "
                    "when it boils or when there is no water in it. It comes in four colours, "
                    "and every part of it can be replaced if it breaks.",
                ),
            ),
        ],
    }
)

validation = (
    pb.Validate(data=conversations, tbl_name="conversations", label="Chat data for fine-tuning")
    .col_vals_chat_format(columns="messages")  # STEP 1: well-formed conversations
    .col_vals_chat_format(                     # STEP 2: ending with a reply
        columns="messages", first_role="user", last_role="assistant"
    )
    .col_vals_token_len(                       # STEP 3: 60 words at most, in all
        columns="text",
        tokenizer="whitespace",
        max_val=60,
        pre=lambda df: df.with_columns(
            text=pl.col("messages")
            .list.eval(pl.element().struct.field("content"))
            .list.join(" ")
        ),
    )
    .interrogate()
)
```

```python
validation.get_step_report(i=2)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
