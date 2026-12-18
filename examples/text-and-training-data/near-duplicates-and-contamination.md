# Near Duplicates and Contamination

Validation of help center articles that will be used to fine-tune a model:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 3*, with the groups of near duplicates:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl

articles = pl.DataFrame(
    {
        "article_id": list(range(101, 111)),
        "text": [
            "To reset your password, open Settings, choose Account, and select Reset password. "
            "We send a link to your email address, and it works for one hour.",
            "You can pay with a credit card, a debit card, or a bank transfer. Invoices are sent "
            "at the start of each month, and you can download them from the Billing page.",
            "To reset your password, open Settings, choose Account, and select Reset password. "
            "We send a link to your email address, and it works for one hour.",
            "Q: How do I change the email address on my account? A: Open Settings, choose "
            "Account, and type the new address under Email.",
            "to reset your password open settings choose account and select reset password. "
            "we send a link to your email address and it works for one hour!",
            "Exports are made as CSV files, with one row for each order. Large exports are "
            "split into several files, which are sent to you as a single zip archive.",
            "You can pay with a credit card, a debit card, or a bank transfer. Invoices are sent "
            "at the start of each month, and you can download them from the Invoices page.",
            "To add a team member, open Settings, choose Team, and select Invite. The new member "
            "gets an email with a link to join, which works for seven days.",
            "Your data is kept for as long as your account is open. When you close your account, "
            "it is deleted after thirty days, and backups are deleted after ninety.",
            "Two-factor sign-in adds a code from your phone to your password. Turn it on under "
            "Settings, Security, and keep the backup codes somewhere safe.",
        ],
    }
)

# The questions that the fine-tuned model will be evaluated on
eval_questions = pl.DataFrame(
    {
        "question": [
            "How do I change the email address on my account?",
            "Can I get a refund if I cancel my plan in the middle of the month?",
            "What file formats can I use to export my orders?",
        ]
    }
)

validation = (
    pb.Validate(data=articles, tbl_name="articles", label="Help center articles for fine-tuning")
    .rows_distinct(columns_subset="text")               # STEP 1: exact copies
    .rows_near_distinct(columns="text")                 # STEP 2: copies with small changes
    .rows_near_distinct(columns="text", threshold=0.7)  # STEP 3: and with larger ones
    .rows_not_contaminated(                             # STEP 4: no questions of the evaluation
        columns="text", reference=eval_questions, reference_columns="question", ngram=8
    )
    .interrogate()
)
```

```python
validation.get_step_report(i=3)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
