# pb standard list

List the standards of a directory (or the standard of a YAML file).

``` bash
pb standard list [OPTIONS] [STANDARD]
```

Each standard is shown with its version, owner, number of steps, the tables it applies to, and its file. A standard that can't be read is an error, with the file named, so this also checks the files of a registry.

Full `--help` output

    Usage: pb standard list [OPTIONS] STANDARD

      List the standards of a directory (or the standard of a YAML file).

      Each standard is shown with its version, owner, number of steps, the tables
      it applies to, and its file. A standard that can't be read is an error, with
      the file named, so this also checks the files of a registry.

      Examples:

      pb standard list standards/
      pb standard list email-fields.yaml

    Options:
      --allow-python  Run Python code in the standards (python: blocks beyond the
                      column and table selectors). The code has full access to
                      your system, so only use this with standards you trust
      --help          Show this message and exit.

## Arguments

`STANDARD: PATH`  
Optional.

## Options

`--allow-python`  
Run Python code in the standards (python: blocks beyond the column and table selectors). The code has full access to your system, so only use this with standards you trust

## Examples

``` bash

pb standard list standards/
pb standard list email-fields.yaml
```
