# pb compose

Compose a YAML configuration with Hydra and print the result.

``` bash
pb compose [OPTIONS] [VALIDATION_FILE] [OVERRIDES]...
```

VALIDATION_FILE is a YAML config whose `defaults:` list selects options from config groups. OVERRIDES select other options or set values. Without a VALIDATION_FILE, the config is made up of the groups selected in OVERRIDES.

The output is a plain YAML config with nothing left to compose, so `pb run` gives the same result for it as for the composed config. The exception is a config with `_target_` objects, which are only made when the composed config itself is run (a warning says when the output has one). This needs the `hydra` extra.

Full `--help` output

    Usage: pb compose [OPTIONS] [VALIDATION_FILE] [OVERRIDES]...

      Compose a YAML configuration with Hydra and print the result.

      VALIDATION_FILE is a YAML config whose 'defaults:' list selects options from
      config groups. OVERRIDES select other options or set values. Without a
      VALIDATION_FILE, the config is made up of the groups selected in OVERRIDES.

      The output is a plain YAML config with nothing left to compose, so 'pb run'
      gives the same result for it as for the composed config. The exception is a
      config with '_target_' objects, which are only made when the composed config
      itself is run (a warning says when the output has one). This needs the
      'hydra' extra.

      Examples:

      pb compose composed_config.yaml
      pb compose composed_config.yaml pointblank/thresholds=strict > plain_config.yaml
      pb compose pointblank/tbl=small_table pointblank/checks=[ids] --config-dir config

    Options:
      --config-dir DIRECTORY  Directory of config groups to add to the search path
      --help                  Show this message and exit.

## Arguments

`VALIDATION_FILE`  
Optional.

`OVERRIDES`  
Optional.

## Options

`--config-dir: DIRECTORY`  
Directory of config groups to add to the search path

## Examples

``` bash

pb compose composed_config.yaml
pb compose composed_config.yaml pointblank/thresholds=strict > plain_config.yaml
pb compose pointblank/tbl=small_table pointblank/checks=[ids] --config-dir config
```
