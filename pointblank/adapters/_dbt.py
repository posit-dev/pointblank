from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from pointblank.adapters._base import ContractAdapter, ContractImport, MappedConstraint
from pointblank.adapters._common import (
    _deduplicated,
    _dtype_kind,
    _exportable_kwargs,
    _step_columns,
    _validate_step_kwargs,
    _with_nulls_allowed,
)
from pointblank.adapters._registry import register_adapter

_DBT_TYPE_MAP: dict[str, str] = {
    "integer": "Int64",
    "int": "Int64",
    "bigint": "Int64",
    "smallint": "Int64",
    "tinyint": "Int64",
    "float": "Float64",
    "double": "Float64",
    "numeric": "Float64",
    "decimal": "Float64",
    "number": "Float64",
    "real": "Float64",
    "string": "String",
    "text": "String",
    "varchar": "String",
    "char": "String",
    "character varying": "String",
    "boolean": "Boolean",
    "bool": "Boolean",
    "date": "Date",
    "datetime": "Datetime",
    "timestamp": "Datetime",
    "timestamp_ntz": "Datetime",
    "timestamp_tz": "Datetime",
    "time": "Time",
}


_NOT_EMPTY_STRING = "dbt_utils.not_empty_string"
_UNIQUE_COMBINATION = "dbt_utils.unique_combination_of_columns"

# The dbt types for the kinds of values
_DBT_TYPES = {
    "integer": "integer",
    "number": "float",
    "string": "string",
    "boolean": "boolean",
    "datetime": "timestamp",
    "date": "date",
    "time": "time",
}


def _normalize_dbt_type(raw_type: str) -> str | None:
    raw_lower = raw_type.lower().strip()
    # Strip precision/scale suffixes like "varchar(256)" or "numeric(10,2)"
    base_type = raw_lower.split("(")[0].strip()
    return _DBT_TYPE_MAP.get(base_type)


@register_adapter("dbt")
class DbtAdapter(ContractAdapter):
    """Adapter for dbt schema.yml (models and sources).

    Supports import from dbt `schema.yml` files (or equivalent dicts), and export of Pointblank
    validations back to dbt schema.yml format.

    Handles both the legacy `tests` key and the newer `data_tests` key for column-level tests, with
    a test's arguments given directly or under `arguments:` (dbt 1.10+).
    """

    format_name = "dbt"
    file_extensions = [".yml", ".yaml"]
    supports_import = True
    supports_export = True

    @staticmethod
    def detect(source: Any) -> bool:
        if isinstance(source, dict):
            return _is_dbt_schema(source)

        if isinstance(source, str):
            path = Path(source)
            if path.suffix in (".yml", ".yaml") and path.exists():
                try:
                    with open(path, encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                    return isinstance(data, dict) and _is_dbt_schema(data)
                except (yaml.YAMLError, OSError):
                    return False

        return False

    def import_contract(self, source: Any, **kwargs: Any) -> ContractImport:
        """Import a dbt schema.yml document.

        Parameters
        ----------
        source
            A file path (str) to a .yml/.yaml file, or a dict with the schema content.
        model
            For files with multiple models/sources, the name of the model to import. If `None`, the
            first model (or source table) is used.
        **kwargs
            Additional options.

        Returns
        -------
        ContractImport
            The import result.
        """
        source_path = None

        if isinstance(source, str):
            source_path = source
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"dbt schema file not found: {source}")
            with open(path, encoding="utf-8") as f:
                doc = yaml.safe_load(f)
        elif isinstance(source, dict):
            doc = source
        else:
            raise TypeError(
                f"dbt source must be a file path (str) or dict, got {type(source).__name__}"
            )

        if not isinstance(doc, dict):
            raise ValueError("dbt schema.yml must be a YAML mapping at the top level.")

        model_def = self._extract_model(doc, **kwargs)
        return self._parse_model(model_def, source_path=source_path)

    def export_contract(
        self,
        validation_or_contract: Any,
        destination: str | None = None,
        **kwargs: Any,
    ) -> str | dict[str, Any]:
        """Export a Validate or Contract to dbt schema.yml format.

        Parameters
        ----------
        validation_or_contract
            A `Validate` or `Contract` object.
        destination
            Optional file path to write the YAML.
        **kwargs
            Not currently used.

        Returns
        -------
        dict
            The dbt schema.yml document as a dict.
        """
        from pointblank.contract import Contract
        from pointblank.validate import Validate

        if isinstance(validation_or_contract, Contract):
            doc = self._export_from_contract(validation_or_contract)
        elif isinstance(validation_or_contract, Validate):
            doc = self._export_from_validate(validation_or_contract)
        else:
            raise TypeError(
                f"Expected a Validate or Contract object, "
                f"got {type(validation_or_contract).__name__}"
            )

        if destination is not None:
            path = Path(destination)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                yaml.dump(doc, f, default_flow_style=False, sort_keys=False)

        return doc

    # ── helpers ──────────────────────────────────────────────────────────

    def _extract_model(self, doc: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        model_name = kwargs.get("model")

        # Collect candidate model/source definitions
        candidates: list[dict[str, Any]] = []

        for model in doc.get("models", []):
            candidates.append(model)

        for src in doc.get("sources", []):
            for table in src.get("tables", []):
                candidates.append(table)

        if not candidates:
            raise ValueError("No models or source tables found in this dbt schema.yml document.")

        if model_name is None:
            return candidates[0]

        for candidate in candidates:
            if candidate.get("name") == model_name:
                return candidate

        available = [c.get("name", "<unnamed>") for c in candidates]
        raise ValueError(f"Model '{model_name}' not found. Available: {available}")

    def _parse_model(
        self, model_def: dict[str, Any], source_path: str | None = None
    ) -> ContractImport:
        columns: list[tuple[str, str | None]] = []
        constraints: list[MappedConstraint] = []
        warnings: list[str] = []
        metadata: dict[str, Any] = {}

        if "name" in model_def:
            metadata["title"] = model_def["name"]
        if "description" in model_def:
            metadata["description"] = model_def["description"]

        total_constraints = 0

        for col_def in model_def.get("columns", []):
            col_name = col_def.get("name", "")
            raw_type = col_def.get("data_type", "")
            dtype = _normalize_dbt_type(raw_type) if raw_type else None
            columns.append((col_name, dtype))

            for test in _tests_to_run(col_def):
                total_constraints += 1

                if isinstance(test, str):
                    self._map_simple_test(test, col_name, constraints, warnings)
                elif isinstance(test, dict):
                    self._map_dict_test(test, col_name, constraints, warnings)
                else:
                    warnings.append(
                        f"Column '{col_name}': unrecognized test format {type(test).__name__} — skipped."
                    )

            # The constraints of a model contract
            for constraint in col_def.get("constraints") or []:
                total_constraints += 1
                if not _map_model_constraint(constraint, [col_name], constraints):
                    warnings.append(
                        f"Column '{col_name}': dbt constraint {_constraint_type(constraint)!r} has no "
                        f"Pointblank equivalent — skipped."
                    )

        # Model-level constraints, each with its own `columns:`
        for constraint in model_def.get("constraints") or []:
            total_constraints += 1
            col_names = constraint.get("columns") if isinstance(constraint, dict) else None
            if not _map_model_constraint(constraint, col_names, constraints):
                warnings.append(
                    f"Model-level constraint {_constraint_type(constraint)!r} has no Pointblank "
                    f"equivalent — skipped."
                )

        # Model-level tests
        for test in _tests_to_run(model_def):
            total_constraints += 1
            if isinstance(test, dict):
                self._map_model_level_test(test, constraints, warnings)
            else:
                warnings.append(f"Model-level test {test!r} — skipped (not yet supported).")

        coverage = 1.0
        if total_constraints > 0:
            mapped_count = total_constraints - len(warnings)
            coverage = mapped_count / total_constraints

        return ContractImport(
            source_format="dbt",
            source_path=source_path,
            source_version=str(model_def.get("version", "")),
            columns=columns,
            constraints=_deduplicated(constraints),
            metadata=metadata,
            warnings=warnings,
            coverage=coverage,
        )

    def _map_simple_test(
        self,
        test_name: str,
        col_name: str,
        constraints: list[MappedConstraint],
        warnings: list[str],
    ) -> None:
        if test_name == "not_null":
            constraints.append(
                MappedConstraint(
                    method="col_vals_not_null",
                    kwargs={"columns": col_name},
                    source_description=f"test: not_null on {col_name}",
                )
            )
        elif test_name == "unique":
            constraints.append(
                MappedConstraint(
                    method="rows_distinct",
                    kwargs={"columns_subset": col_name},
                    source_description=f"test: unique on {col_name}",
                )
            )
        elif test_name == _NOT_EMPTY_STRING:
            constraints.append(_not_empty_string_constraint(col_name, {}))
        else:
            warnings.append(
                f"Column '{col_name}': dbt test '{test_name}' has no Pointblank equivalent — skipped."
            )

    def _map_dict_test(
        self,
        test: dict[str, Any],
        col_name: str,
        constraints: list[MappedConstraint],
        warnings: list[str],
    ) -> None:
        test_name = next(iter(test), "unknown")
        args, where = _test_settings(test.get(test_name))
        if where is not None:
            warnings.append(
                f"Column '{col_name}': dbt test '{test_name}' has a `where` condition "
                f"({where!r}), so it checks only some rows — skipped."
            )
            return

        if "not_null" in test:
            constraints.append(
                MappedConstraint(
                    method="col_vals_not_null",
                    kwargs={"columns": col_name},
                    source_description=f"test: not_null on {col_name}",
                )
            )
        elif "unique" in test:
            constraints.append(
                MappedConstraint(
                    method="rows_distinct",
                    kwargs={"columns_subset": col_name},
                    source_description=f"test: unique on {col_name}",
                )
            )
        elif _NOT_EMPTY_STRING in test:
            constraints.append(
                _not_empty_string_constraint(col_name, test[_NOT_EMPTY_STRING] or {})
            )
        elif "accepted_values" in test:
            values = args.get("values")
            if not isinstance(values, list) or not values:
                warnings.append(
                    f"Column '{col_name}': dbt test 'accepted_values' has no `values` — skipped."
                )
                return
            # dbt's test lets nulls pass
            constraints.append(
                MappedConstraint(
                    method="col_vals_in_set",
                    kwargs={"columns": col_name, "set": _with_nulls_allowed(values)},
                    source_description=f"test: accepted_values {values} on {col_name}",
                )
            )
        elif "relationships" in test:
            ref_model = args.get("to", "?")
            ref_field = args.get("field", "?")
            warnings.append(
                f"Column '{col_name}': relationship test ({col_name} → {ref_model}.{ref_field}) "
                f"skipped (cross-table validation not supported)."
            )
        else:
            test_name = next(iter(test), "unknown")
            warnings.append(
                f"Column '{col_name}': dbt test '{test_name}' has no Pointblank equivalent — skipped."
            )

    def _map_model_level_test(
        self,
        test: dict[str, Any],
        constraints: list[MappedConstraint],
        warnings: list[str],
    ) -> None:
        test_name = next(iter(test), "unknown")
        args, where = _test_settings(test.get(test_name))
        if where is not None:
            warnings.append(
                f"Model-level test '{test_name}' has a `where` condition ({where!r}), so it "
                f"checks only some rows — skipped."
            )
        elif "unique" in test or _UNIQUE_COMBINATION in test:
            combo = args.get("combination_of_columns") or args.get("columns", [])
            if combo:
                constraints.append(
                    MappedConstraint(
                        method="rows_distinct",
                        kwargs={"columns_subset": combo},
                        source_description=f"model test: unique combination {combo}",
                    )
                )
            else:
                warnings.append("Model-level unique test with no columns — skipped.")
        else:
            test_name = next(iter(test), "unknown")
            warnings.append(
                f"Model-level test '{test_name}' has no Pointblank equivalent — skipped."
            )

    def _export_from_contract(self, contract: Any) -> dict[str, Any]:
        columns: list[dict[str, Any]] = []
        model_tests: list[Any] = []

        if contract.schema is not None and contract.schema.columns is not None:
            for col_name, col_dtype in contract.schema.columns:
                col_def: dict[str, Any] = {"name": col_name}
                dbt_type = _pb_dtype_to_dbt_type(str(col_dtype)) if col_dtype else None
                if dbt_type:
                    col_def["data_type"] = dbt_type
                columns.append(col_def)

        col_map = {c["name"]: c for c in columns}

        for step in contract.steps:
            kwargs = _exportable_kwargs(step.method, step.kwargs)
            if kwargs is not None:
                _apply_step_to_dbt_columns(step.method, kwargs, col_map, columns, model_tests)

        model: dict[str, Any] = {"name": contract.name}
        if contract.description:
            model["description"] = contract.description
        model["columns"] = columns
        if model_tests:
            model["data_tests"] = model_tests

        return {"version": 2, "models": [model]}

    def _export_from_validate(self, validation: Any) -> dict[str, Any]:
        columns: list[dict[str, Any]] = []
        col_map: dict[str, dict[str, Any]] = {}
        model_tests: list[Any] = []

        for step in validation.validation_info:
            method = step.assertion_type
            kwargs = _exportable_kwargs(method, _validate_step_kwargs(step))
            if kwargs is not None:
                _apply_step_to_dbt_columns(method, kwargs, col_map, columns, model_tests)

        model_name = ""
        if hasattr(validation, "_tbl_name") and validation._tbl_name:
            model_name = validation._tbl_name

        model: dict[str, Any] = {"name": model_name, "columns": columns}
        if model_tests:
            model["data_tests"] = model_tests
        return {"version": 2, "models": [model]}


def _tests_to_run(definition: dict[str, Any]) -> list[Any]:
    """The tests of a column or a model that dbt runs, each as its name or as `{name: settings}`."""
    tests = []

    # dbt uses "tests" (legacy) or "data_tests" (v1.8+)
    for test in definition.get("data_tests") or definition.get("tests") or []:
        # The name can also be in a `test_name:` key next to the settings
        if isinstance(test, dict) and "test_name" in test:
            test = {test["test_name"]: test}

        settings = next(iter(test.values()), None) if isinstance(test, dict) else None
        if isinstance(settings, dict):
            config = settings.get("config")
            enabled = config.get("enabled") if isinstance(config, dict) else None
            if enabled is False or settings.get("enabled") is False:
                continue

        tests.append(test)

    return tests


def _test_settings(config: Any) -> tuple[dict[str, Any], Any]:
    """The arguments of a dbt test, and its `where` condition (`None` if it has none).

    From dbt 1.10 on, a test's arguments are under `arguments:` and its settings (such as `where:`)
    are under `config:`; before that, both could be given directly.
    """
    config = config if isinstance(config, dict) else {}
    args = config.get("arguments", config)
    test_config = config.get("config")
    where = test_config.get("where") if isinstance(test_config, dict) else None
    if where is None:
        where = config.get("where")
    return (args if isinstance(args, dict) else {}), where


def _not_empty_string_constraint(col_name: str, config: dict[str, Any]) -> MappedConstraint:
    # The test's settings are under `arguments:` from dbt 1.10 on
    args = config.get("arguments", config) if isinstance(config, dict) else {}
    args = args if isinstance(args, dict) else {}
    source_description = f"test: {_NOT_EMPTY_STRING} on {col_name}"

    # dbt's test lets nulls pass; by default it trims the values first, so a string of only
    # whitespace fails (as with `col_vals_not_blank()`), and without trimming only `""` fails
    if args.get("trim_whitespace", True) is False:
        return MappedConstraint(
            method="col_vals_ne",
            kwargs={"columns": col_name, "value": "", "na_pass": True},
            source_description=f"{source_description} (trim_whitespace: false)",
        )
    return MappedConstraint(
        method="col_vals_not_blank",
        kwargs={"columns": col_name, "na_pass": True},
        source_description=source_description,
    )


def _constraint_type(constraint: Any) -> Any:
    return constraint.get("type") if isinstance(constraint, dict) else constraint


def _map_model_constraint(
    constraint: Any, col_names: Any, constraints: list[MappedConstraint]
) -> bool:
    """Map a constraint of a model contract, and return whether it has an equivalent."""
    kind = _constraint_type(constraint)
    if kind not in ("not_null", "unique", "primary_key"):
        return False
    if not isinstance(col_names, list) or not col_names:
        return False

    if kind in ("not_null", "primary_key"):
        for col_name in col_names:
            constraints.append(
                MappedConstraint(
                    method="col_vals_not_null",
                    kwargs={"columns": col_name},
                    source_description=f"constraint: {kind} on {col_name}",
                )
            )
    if kind in ("unique", "primary_key"):
        constraints.append(
            MappedConstraint(
                method="rows_distinct",
                # The values of several columns are distinct together
                kwargs={"columns_subset": col_names[0] if len(col_names) == 1 else col_names},
                source_description=f"constraint: {kind} on {', '.join(col_names)}",
            )
        )
    return True


def _is_dbt_schema(data: dict[str, Any]) -> bool:
    if "models" in data and isinstance(data.get("models"), list):
        return True
    if "sources" in data and isinstance(data.get("sources"), list):
        return True
    return False


def _pb_dtype_to_dbt_type(dtype: str) -> str | None:
    kind = _dtype_kind(dtype)
    return _DBT_TYPES.get(kind) if kind is not None else None


def _apply_step_to_dbt_columns(
    method: str,
    kwargs: dict[str, Any],
    col_map: dict[str, dict[str, Any]],
    columns: list[dict[str, Any]],
    model_tests: list[Any] | None = None,
) -> None:
    col_list = _step_columns(kwargs)
    if col_list is None:
        return

    # Values of several columns that are distinct together are checked by a test of the model
    if method == "rows_distinct" and len(col_list) > 1:
        test = {_UNIQUE_COMBINATION: {"combination_of_columns": col_list}}
        if model_tests is not None and test not in model_tests:
            model_tests.append(test)
        return

    for col in col_list:
        if col not in col_map:
            col_def: dict[str, Any] = {"name": col}
            columns.append(col_def)
            col_map[col] = col_def

        col_def = col_map[col]
        if "data_tests" not in col_def:
            col_def["data_tests"] = []

        tests: list[Any] = col_def["data_tests"]

        if method == "col_vals_not_null":
            if "not_null" not in tests:
                tests.append("not_null")
        elif method == "rows_distinct":
            if "unique" not in tests:
                tests.append("unique")
        elif method == "col_vals_in_set" and "set" in kwargs:
            tests.append({"accepted_values": {"values": kwargs["set"]}})
        elif method == "col_vals_not_blank" or (
            method == "col_vals_ne" and kwargs.get("value") == ""
        ):
            # dbt's test lets nulls pass, so a check that fails them also needs `not_null`
            if not kwargs.get("na_pass", False) and "not_null" not in tests:
                tests.append("not_null")
            if method == "col_vals_not_blank":
                tests.append(_NOT_EMPTY_STRING)
            else:
                tests.append({_NOT_EMPTY_STRING: {"trim_whitespace": False}})
