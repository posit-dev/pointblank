# pb standard

Apply data standards: validation plans written once and applied to many tables.

``` bash
pb standard COMMAND [ARGS]...
```

A standard is a YAML file written by pb.Standard.to_yaml() (or by hand), and a directory of these files is a registry of standards (pb.StandardsRegistry). Each standard chooses the tables of a source it applies to (with its applies_to selector) and validates each one separately.

Full `--help` output

    Usage: pb standard [OPTIONS] COMMAND [ARGS]...

      Apply data standards: validation plans written once and applied to many
      tables.

      A standard is a YAML file written by pb.Standard.to_yaml() (or by hand), and
      a directory of these files is a registry of standards
      (pb.StandardsRegistry). Each standard chooses the tables of a source it
      applies to (with its applies_to selector) and validates each one separately.

      Examples:

      pb standard apply email-fields.yaml --source warehouse/
      pb standard apply standards/ --source duckdb:///warehouse.ddb --fail-on error
      pb standard tables standards/ --source duckdb:///warehouse.ddb
      pb standard list standards/

    Options:
      --help  Show this message and exit.

    Commands:
      apply   Apply a standard (or a directory of standards) to the tables of...
      list    List the standards of a directory (or the standard of a YAML...
      tables  List the tables of a source that a standard (or each of a...

## Commands

`apply`  
[Apply a standard (or a directory of standards) to the tables of a source.](standard/apply.md)

`tables`  
[List the tables of a source that a standard (or each of a directory of standards) applies to.](standard/tables.md)

`list`  
[List the standards of a directory (or the standard of a YAML file).](standard/list.md)

## Examples

``` bash

pb standard apply email-fields.yaml --source warehouse/
pb standard apply standards/ --source duckdb:///warehouse.ddb --fail-on error
pb standard tables standards/ --source duckdb:///warehouse.ddb
pb standard list standards/
```
