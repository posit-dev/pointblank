# pb make-template

Create a validation script or YAML configuration template.

```bash
pb make-template [OPTIONS] [OUTPUT_FILE]
```

* Creates a sample Python script or YAML configuration with examples showing how to use Pointblank
* for data validation. The template type is determined by the file extension:
* .py files create Python script templates
* .yaml/.yml files create YAML configuration templates

Edit the template to add your own data loading and validation rules, then run it with `pb run`.

OUTPUT\_FILE is the path where the template will be created. A file that's already there
isn't replaced unless you use `--overwrite`.

```
Usage: pb make-template [OPTIONS] [OUTPUT_FILE]

  Create a validation script or YAML configuration template.

  Creates a sample Python script or YAML configuration with examples showing
  how to use Pointblank for data validation. The template type is determined
  by the file extension: - .py files create Python script templates -
  .yaml/.yml files create YAML configuration templates

  Edit the template to add your own data loading and validation rules, then
  run it with 'pb run'.

  OUTPUT_FILE is the path where the template will be created. A file that's
  already there isn't replaced unless you use --overwrite.

  Examples:

  pb make-template my_validation.py        # Creates Python script template
  pb make-template my_validation.yaml      # Creates YAML config template
  pb make-template validation_template.yml # Creates YAML config template
  pb make-template my_validation.py --overwrite  # Replaces the file

Options:
  --overwrite  Replace OUTPUT_FILE if it already exists
  --help       Show this message and exit.
```

## Arguments

::: {.definition-list}

* `OUTPUT_FILE: PATH`
  - Optional.

:::

## Options

::: {.definition-list}

* `--overwrite`
  - Replace OUTPUT\_FILE if it already exists

:::

## Examples

```bash

pb make-template my_validation.py        # Creates Python script template
pb make-template my_validation.yaml      # Creates YAML config template
pb make-template validation_template.yml # Creates YAML config template
pb make-template my_validation.py --overwrite  # Replaces the file
```
