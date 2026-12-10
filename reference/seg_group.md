# seg\_group()

Group together values for segmentation.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/segments.py#L33-L171)

```python
seg_group(values)
```

Many validation methods have a `segments=` argument that can be used to specify one or more
columns, or certain values within a column, to create segments for validation (e.g.,
[`col_vals_gt()`](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt),
[`col_vals_regex()`](Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex), etc.). When passing in a column, or
a tuple with a column and certain values, a segment will be created for each individual value
within the column or given values. The [seg\_group()](seg_group.md#pointblank.seg_group) selector enables values to be grouped
together into a segment. For example, if you were to create a segment for a column "region",
investigating just "North" and "South" regions, a typical segment would look like:

`segments=("region", ["North", "South"])`

This would create two validation steps, one for each of the regions. If you wanted to group
these two regions into a single segment, you could use the [seg\_group()](seg_group.md#pointblank.seg_group) function like this:

`segments=("region", pb.seg_group(["North", "South"]))`

You could create a second segment for "East" and "West" regions like this:

`segments=("region", pb.seg_group([["North", "South"], ["East", "West"]]))`

There will be a validation step created for every segment. Note that if there aren't any
segments created using [seg\_group()](seg_group.md#pointblank.seg_group) (or any other segment expression), the validation step will
fail to be evaluated during the interrogation process. Such a failure to evaluate will be
reported in the validation results but it won't affect the interrogation process overall
(i.e., the process won't be halted).

## Parameters

::: {.definition-list}

* `values: list[Any]`
  - A list of values to be grouped into a segment. This can be a single list or a list of lists.

:::

## Returns

::: {.definition-list}

* `Segment`
  - A `Segment` object, which can be used to combine values into a segment.

:::

## Examples

Let's say we're analyzing sales from our local bookstore, and want to check the number of books
sold for the month exceeds a certain threshold. We could pass in the argument
`segments="genre"`, which would return a segment for each unique genre in the datasets. We could
also pass in `segments=("genre", ["Fantasy", "Science Fiction"])`, to only create segments for
those two genres. However, if we wanted to group these two genres into a single segment, we
could use the [seg\_group()](seg_group.md#pointblank.seg_group) function.

```{.python .cell-code}
import pointblank as pb
import polars as pl

tbl = pl.DataFrame(
    {
        "title": [
            "The Hobbit",
            "Harry Potter and the Sorcerer's Stone",
            "The Lord of the Rings",
            "A Game of Thrones",
            "The Name of the Wind",
            "The Girl with the Dragon Tattoo",
            "The Da Vinci Code",
            "The Hitchhiker's Guide to the Galaxy",
            "The Martian",
            "Brave New World"
        ],
        "genre": [
            "Fantasy",
            "Fantasy",
            "Fantasy",
            "Fantasy",
            "Fantasy",
            "Mystery",
            "Mystery",
            "Science Fiction",
            "Science Fiction",
            "Science Fiction",
        ],
        "units_sold": [875, 932, 756, 623, 445, 389, 678, 534, 712, 598],
    }
)

validation = (
    pb.Validate(data=tbl)
    .col_vals_gt(
        columns="units_sold",
        value=500,
        segments=("genre", pb.seg_group(["Fantasy", "Science Fiction"]))
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The Fantasy and Science Fiction books form a single segment, so the report has one step with
eight test units. Only *The Name of the Wind* (445 units sold) falls short of the threshold,
and the Mystery books aren't checked at all.

What's more, we can create multiple segments, combining the genres in different ways.

```{.python .cell-code}
validation = (
    pb.Validate(data=tbl)
    .col_vals_gt(
        columns="units_sold",
        value=500,
        segments=("genre", pb.seg_group([
            ["Fantasy", "Science Fiction"],
            ["Fantasy", "Mystery"],
            ["Mystery", "Science Fiction"]
        ]))
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Each group becomes its own step in the report. The Fantasy and Science Fiction segment has one
failing test unit (445 units sold), the Fantasy and Mystery segment has two (445 and 389), and
the Mystery and Science Fiction segment has one (389). A genre can appear in more than one
group, so the same row may be checked in several steps.
