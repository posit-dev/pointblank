# MultiValidate.add()

Add more validations.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/multivalidate.py#L357-L399)

``` python
MultiValidate.add(*validations)
```

## Parameters

`*validations: Validate | PipelineResult`  
Interrogated [Validate](../reference/Validate.md#pointblank.Validate) objects, or [PipelineResult](../reference/PipelineResult.md#pointblank.PipelineResult) objects (which add their source and target validations).

## Returns

`MultiValidate`  
The same [MultiValidate](../reference/MultiValidate.md#pointblank.MultiValidate) object, with the validations added (so calls can be chained).

## Examples

Runs can be added one at a time, as they finish:

``` python
import pointblank as pb

multi = pb.MultiValidate()

for dataset in ["small_table", "game_revenue"]:
    validation = (
        pb.Validate(data=pb.load_dataset(dataset=dataset), tbl_name=dataset)
        .col_count_match(count=8)
        .interrogate()
    )
    multi.add(validation)

len(multi)
```

    2

With `order="time"` (the default), each added run is put in its place by the time its interrogation ended, so the order doesn't depend on when it was added.

A run that's already in the object (the same [Validate](../reference/Validate.md#pointblank.Validate) object, or a run with the same run ID, as when one results file is a copy of another) is skipped with a warning, so that it doesn't count twice.
