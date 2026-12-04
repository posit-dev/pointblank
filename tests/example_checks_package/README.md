# pointblank-example-checks

An example of a package that provides check collections and a thresholds preset to
[Pointblank](https://github.com/posit-dev/pointblank). Once it's installed, a composed
Pointblank config can select what it provides by name:

```yaml
defaults:
  - override /pointblank/thresholds: example/no_failures
  - override /pointblank/checks:
      - example/ids
      - example/emails
  - _self_

vars:
  id_column: customer_id
  email_column: email

tbl: customers.csv
```

The package has a config tree in `pointblank_example_checks/conf/` and an entry point in
`pyproject.toml` that puts that tree on the Hydra search path. Its only Python code is
`checks.py`, with the custom check that the `example/size` collection makes with a `_target_`
(which runs only with `allow_python=True` or `pb run --allow-python`).

The files are under a directory named after the provider (`example/`), and each check
collection has a `# @package checks.<name>` header with a name that no other collection is
likely to use. Both keep one package's options from replacing another's.
