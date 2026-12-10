# hydra_ablation()

Compose a configuration with Hydra and set up the ablation in it.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/hydra.py#L714-L867)

``` python
hydra_ablation(
    config=None,
    overrides=None,
    config_dir=None,
    evaluate=None,
    set_tbl=None,
    holdout=None,
    namespaces=None,
    allow_python=False,
)
```

This composes the configuration with [`hydra_compose()`](../reference/hydra_compose.md#pointblank.hydra_compose) and then does what [`yaml_ablation()`](../reference/yaml_ablation.md#pointblank.yaml_ablation) does with a plain YAML configuration: it interrogates the validation and sets up the [`Ablation`](../reference/Ablation.md#pointblank.Ablation) that the composed `ablation:` block describes, ready to [`run()`](../reference/Ablation.run.md#pointblank.Ablation.run). The block can be written in the configuration file or selected as an option of the `pointblank/ablation` group, so that one validation can be measured in several ways by changing the selection.

## Parameters

`config: str | Path | None = None`  
The path to a YAML file to compose (see [hydra_compose()](../reference/hydra_compose.md#pointblank.hydra_compose)).

`overrides: Iterable[str] | None = None`  
Hydra overrides (see [hydra_compose()](../reference/hydra_compose.md#pointblank.hydra_compose)).

`config_dir: str | Path | None = None`  
A directory to add to the search path.

`evaluate: Any = None`  
The `evaluate=` function of the ablation. If given, it's used in place of the block's `evaluate:` (which is then not imported), so that the configuration can be used without `allow_python=True`.

`set_tbl: Any = None`  
A table to validate in place of the one in the configuration.

`holdout: Any = None`  
A table to use in place of the block's `holdout:` (as in [yaml_ablation()](../reference/yaml_ablation.md#pointblank.yaml_ablation)).

`namespaces: Iterable[str] | Mapping[str, str] | None = None`  
Modules to make available to Python code in the configuration, as a mapping of aliases to module names or a list of module names. This only has an effect with `allow_python=True`.

`allow_python: bool = False`  
Whether to run the Python code in the configuration: the code of `python:` blocks, the mappings with a `_target_` key (see [hydra_interrogate()](../reference/hydra_interrogate.md#pointblank.hydra_interrogate)), and the block's `evaluate:`, which imports a function. Without this, a configuration with such code raises an error. Only set it for configurations that you trust.

## Returns

`Ablation`  
The ablation, with its variants added but not yet run.

## Raises

`ImportError`  
If neither `hydra-core` nor `lerna` is installed.

`YAMLValidationError`  
If the configuration can't be composed, isn't valid, has no `ablation:` block, or has Python code without `allow_python=True`.

## Examples

Let's write an option of the `pointblank/ablation` group and a configuration that selects it to a temporary directory. The configuration validates the `small_table` dataset, an option that comes with Pointblank.

``` python
import pointblank as pb
import tempfile
from pathlib import Path

config_dir = Path(tempfile.mkdtemp())
(config_dir / "pointblank" / "ablation").mkdir(parents=True)

(config_dir / "pointblank" / "ablation" / "drop_each.yaml").write_text('''
# @package ablation
metric: error
higher_is_better: false
strategies:
- drop_each
''')

(config_dir / "small_table.yaml").write_text('''
defaults:
- override /pointblank/tbl: small_table
- override /pointblank/ablation: drop_each
- _self_

steps:
- col_vals_lt:
    columns: d
    value: 5000
- col_vals_not_null:
    columns: c
''')
```

    193

The `evaluate()` function is passed from Python, so the configuration doesn't need `allow_python=True`.

``` python
def evaluate(train, *, seed):
    sample = train.sample(fraction=1.0, with_replacement=True, seed=seed)
    return abs(sample["d"].mean() - 2000)

ablation = pb.hydra_ablation(config_dir / "small_table.yaml", evaluate=evaluate)

ablation.run()
```

| Ablation report |  |  |  |
|----|----|----|----|
| error on the full table (13 rows): **604 ± 521** (lower is better). Each version was evaluated 5 times; Δ is the mean paired difference from removing the same number of random rows. |  |  |  |
| Variant | Removed | error | Δ vs random |
| **Step 1** Expect that values in `d` should be \< `5000`. | 1 7.7% | 381 ± 391 Δ vs full −223 | −475 \[−1,207, +257\] inconclusive |
| **Step 2** Expect that all values in `c` should not be Null. | 2 15.4% | 1,011 ± 360 Δ vs full +407 | +90 \[−547, +727\] inconclusive |
| Intervals are 95% paired t-intervals, not adjusted for multiple comparisons; verdicts use Holm-adjusted p-values. |  |  |  |

The ablation was set up from the selected option, with a variant for each step of the validation. Another option of the group, or an override like `ablation.strategies=[drop_all]`, changes how the same validation is measured. A key that the option doesn't set is added with a leading `+`, as in `+ablation.repeats=10`.

## See Also

[yaml_ablation()](../reference/yaml_ablation.md#pointblank.yaml_ablation)  
Set up an ablation from a YAML configuration.

[hydra_interrogate()](../reference/hydra_interrogate.md#pointblank.hydra_interrogate)  
Compose a validation configuration with Hydra and run it.

[Ablation](../reference/Ablation.md#pointblank.Ablation)  
Measure how the rows that fail validation steps affect a model trained on the data.
