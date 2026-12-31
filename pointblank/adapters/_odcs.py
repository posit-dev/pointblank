from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from pointblank.adapters._base import ContractAdapter, ContractImport, MappedConstraint
from pointblank.adapters._common import (
    _deduplicated,
    _dtype_kind,
    _exportable_kwargs,
    _is_number,
    _length_constraints,
    _set_lengths,
    _step_columns,
    _validate_step_kwargs,
    _with_nulls_allowed,
)
from pointblank.adapters._registry import register_adapter

_ODCS_TYPE_MAP: dict[str, str] = {
    "string": "String",
    "text": "String",
    "varchar": "String",
    "char": "String",
    "integer": "Int64",
    "int": "Int64",
    "bigint": "Int64",
    "smallint": "Int64",
    "tinyint": "Int64",
    "number": "Float64",
    "float": "Float64",
    "double": "Float64",
    "decimal": "Float64",
    "numeric": "Float64",
    "boolean": "Boolean",
    "bool": "Boolean",
    "date": "Date",
    "datetime": "Datetime",
    "timestamp": "Datetime",
    "timestamp_ntz": "Datetime",
    "timestamp_tz": "Datetime",
    "time": "Time",
}

# The ODCS v3.0 logical types for the kinds of values (v3.0 has no logical type for times)
_ODCS_LOGICAL_TYPES = {
    "integer": "integer",
    "number": "number",
    "string": "string",
    "boolean": "boolean",
    "date": "date",
    "datetime": "date",
}

# The `logicalTypeOptions` that are read, and those that aren't rules for the values
_ODCS_READ_OPTIONS = frozenset(
    {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "pattern"}
)
_ODCS_NON_RULE_OPTIONS = frozenset({"timezone", "defaultTimezone"})

# The library quality rules that are read (v3.0 names first, then the v3.1 metric names)
_ODCS_VALID_VALUES_RULES = frozenset({"validValues", "invalidValues"})
_ODCS_NULL_RULES = frozenset({"nullCheck", "nullValues"})
_ODCS_DUPLICATE_RULES = frozenset({"duplicateCount", "duplicateValues"})


def _normalize_odcs_type(raw_type: str) -> str | None:
    raw_lower = raw_type.lower().strip()
    base_type = raw_lower.split("(")[0].strip()
    return _ODCS_TYPE_MAP.get(base_type)


@register_adapter("odcs")
class ODCSAdapter(ContractAdapter):
    """Adapter for the Open Data Contract Standard (ODCS).

    Supports import from ODCS v3.x YAML/JSON documents (a `schema` list of objects with
    `properties`) and from the older v2.x structure (a `dataset` list of tables with `columns`),
    and export of Pointblank validations to ODCS v3.0.2.

    See https://github.com/bitol-io/open-data-contract-standard for the specification.
    """

    format_name = "odcs"
    file_extensions = [".odcs.yml", ".odcs.yaml", ".odcs.json"]
    supports_import = True
    supports_export = True

    @staticmethod
    def detect(source: Any) -> bool:
        if isinstance(source, dict):
            return _is_odcs(source)

        if isinstance(source, str):
            path = Path(source)
            if path.suffix in (".yml", ".yaml", ".json") and path.exists():
                try:
                    with open(path, encoding="utf-8") as f:
                        if path.suffix == ".json":
                            data = json.load(f)
                        else:
                            data = yaml.safe_load(f)
                    return isinstance(data, dict) and _is_odcs(data)
                except (yaml.YAMLError, json.JSONDecodeError, OSError):
                    return False

        return False

    def import_contract(self, source: Any, **kwargs: Any) -> ContractImport:
        """Import an ODCS data contract.

        Parameters
        ----------
        source
            A file path (str) to a YAML/JSON file, or a dict with the contract content.
        table
            For contracts with multiple tables (schema objects, or datasets in v2), the name (or
            physical name) of the table to import. If `None`, the first table is used.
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
                raise FileNotFoundError(f"ODCS contract file not found: {source}")
            with open(path, encoding="utf-8") as f:
                if path.suffix == ".json":
                    doc = json.load(f)
                else:
                    doc = yaml.safe_load(f)
        elif isinstance(source, dict):
            doc = source
        else:
            raise TypeError(
                f"ODCS source must be a file path (str) or dict, got {type(source).__name__}"
            )

        if not isinstance(doc, dict):
            raise ValueError("ODCS document must be a YAML/JSON mapping at the top level.")

        return self._parse_contract(doc, source_path=source_path, **kwargs)

    def export_contract(
        self,
        validation_or_contract: Any,
        destination: str | None = None,
        **kwargs: Any,
    ) -> str | dict[str, Any]:
        """Export a Validate or Contract to ODCS v3.0.2.

        Parameters
        ----------
        validation_or_contract
            A `Validate` or `Contract` object.
        destination
            Optional file path to write the YAML/JSON output.
        **kwargs
            Not currently used.

        Returns
        -------
        dict[str, Any]
            The ODCS document as a dict.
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
                if path.suffix == ".json":
                    json.dump(doc, f, indent=2)
                else:
                    yaml.dump(doc, f, default_flow_style=False, sort_keys=False)

        return doc

    # ── parsing ──────────────────────────────────────────────────────────

    def _parse_contract(
        self,
        doc: dict[str, Any],
        source_path: str | None = None,
        **kwargs: Any,
    ) -> ContractImport:
        metadata: dict[str, Any] = {}
        api_version = doc.get("apiVersion", "")

        version, table_def = self._extract_table(doc, **kwargs)

        # The title and description: v2 has them in an `info` block, v3 at the top level (with
        # the description as an object of `purpose`, `limitations`, and `usage`)
        info = doc.get("info") if isinstance(doc.get("info"), dict) else {}
        description = info.get("description") or doc.get("description") or ""
        if isinstance(description, dict):
            description = description.get("purpose") or ""
        title = info.get("title") or doc.get("datasetName") or doc.get("title") or doc.get("name")
        if not title and version == "v3":
            title = table_def.get("name")
        if title:
            metadata["title"] = title
        if description and isinstance(description, str):
            metadata["description"] = description

        if version == "v3":
            columns, constraints, warnings, total_constraints = self._parse_schema_object(table_def)
        else:
            columns, constraints, warnings, total_constraints = self._parse_table(table_def)

        coverage = 1.0
        if total_constraints > 0:
            mapped_count = total_constraints - len(warnings)
            coverage = mapped_count / total_constraints

        return ContractImport(
            source_format="odcs",
            source_path=source_path,
            source_version=api_version or None,
            columns=columns,
            constraints=_deduplicated(constraints),
            metadata=metadata,
            warnings=warnings,
            coverage=coverage,
        )

    def _extract_table(self, doc: dict[str, Any], **kwargs: Any) -> tuple[str, dict[str, Any]]:
        """The table to import, and whether it's a v3 schema object (`"v3"`) or not (`"v2"`)."""
        table_name = kwargs.get("table")
        dataset = doc.get("dataset") or []
        schema = doc.get("schema") or []

        if isinstance(schema, list) and schema and not dataset:
            # An early v3 form: `schema` as a flat list of columns
            if isinstance(schema[0], dict) and "column" in schema[0]:
                return "v2", {"columns": schema}
            # v3: `schema` as a list of objects (tables), each with its `properties` (columns)
            objects = [obj for obj in schema if isinstance(obj, dict)]
            if objects:
                return "v3", _select_table(objects, table_name, ("name", "physicalName"))

        if not dataset:
            raise ValueError(
                "No tables found in this ODCS document. Expected a list of schema objects with "
                "`properties` under 'schema' (v3), or a list of tables under 'dataset' (v2)."
            )

        return "v2", _select_table(dataset, table_name, ("table", "name"))

    def _parse_schema_object(
        self, obj: dict[str, Any]
    ) -> tuple[
        list[tuple[str, str | list[str] | None]],
        list[MappedConstraint],
        list[str],
        int,
    ]:
        columns: list[tuple[str, str | list[str] | None]] = []
        constraints: list[MappedConstraint] = []
        warnings: list[str] = []
        total_constraints = 0
        primary_key: list[tuple[Any, int, str]] = []

        for index, prop in enumerate(obj.get("properties") or []):
            if not isinstance(prop, dict):
                total_constraints += 1
                warnings.append(f"Property {prop!r} isn't a mapping — skipped.")
                continue

            col_name = prop.get("name", "")
            physical_type = prop.get("physicalType")
            logical_type = prop.get("logicalType")
            dtype = _normalize_odcs_type(physical_type) if isinstance(physical_type, str) else None
            if dtype is None and isinstance(logical_type, str):
                dtype = _normalize_odcs_type(logical_type)
            columns.append((col_name, dtype))

            if prop.get("required") is True:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_not_null",
                        kwargs={"columns": col_name},
                        source_description=f"required: true on {col_name}",
                    )
                )

            if prop.get("unique") is True:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="rows_distinct",
                        kwargs={"columns_subset": col_name},
                        source_description=f"unique: true on {col_name}",
                    )
                )

            if prop.get("primaryKey") is True:
                position = prop.get("primaryKeyPosition")
                primary_key.append(
                    (position if _is_number(position) else float("inf"), index, col_name)
                )

            options = prop.get("logicalTypeOptions")
            if isinstance(options, dict):
                if dtype == "String" or (physical_type is None and logical_type is None):
                    lengths = _length_constraints(col_name, options)
                    total_constraints += len(lengths)
                    constraints.extend(lengths.values())
                    options = {key: options[key] for key in options if key not in lengths}
                total_constraints += _map_type_options(col_name, options, constraints, warnings)

            for item in _quality_items(prop):
                total_constraints += 1
                _map_property_quality(col_name, item, constraints, warnings)

        # A primary key: each of its columns has values, and their values are distinct together
        if primary_key:
            key_columns = [name for _, _, name in sorted(primary_key)]
            for col_name in key_columns:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_not_null",
                        kwargs={"columns": col_name},
                        source_description=f"primaryKey: true on {col_name} (not null)",
                    )
                )
            total_constraints += 1
            constraints.append(
                MappedConstraint(
                    method="rows_distinct",
                    kwargs={
                        "columns_subset": key_columns[0] if len(key_columns) == 1 else key_columns
                    },
                    source_description=f"primaryKey: {key_columns} (unique)",
                )
            )

        for item in _quality_items(obj):
            total_constraints += 1
            _map_table_quality(item, constraints, warnings)

        return columns, constraints, warnings, total_constraints

    def _parse_table(
        self, table_def: dict[str, Any]
    ) -> tuple[
        list[tuple[str, str | list[str] | None]],
        list[MappedConstraint],
        list[str],
        int,
    ]:
        columns: list[tuple[str, str | list[str] | None]] = []
        constraints: list[MappedConstraint] = []
        warnings: list[str] = []
        total_constraints = 0
        primary_key: list[str] = []

        col_defs = table_def.get("columns", [])

        for col_def in col_defs:
            col_name = col_def.get("column") or col_def.get("name", "")
            logical_type = col_def.get("logicalType") or col_def.get("type", "")
            dtype = _normalize_odcs_type(logical_type) if logical_type else None
            columns.append((col_name, dtype))

            # isNullable: false → col_vals_not_null
            is_nullable = col_def.get("isNullable")
            if is_nullable is False:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_not_null",
                        kwargs={"columns": col_name},
                        source_description=f"isNullable: false on {col_name}",
                    )
                )

            # isUnique: true → rows_distinct
            is_unique = col_def.get("isUnique")
            if is_unique is True:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="rows_distinct",
                        kwargs={"columns_subset": col_name},
                        source_description=f"isUnique: true on {col_name}",
                    )
                )

            # isPrimaryKey: true → not null, and distinct together with the other key columns
            if col_def.get("isPrimaryKey") is True:
                primary_key.append(col_name)

            # The rules for values let nulls pass (a null is ruled out by `isNullable: false`)
            enum_values = col_def.get("enum") or col_def.get("values")
            if enum_values and isinstance(enum_values, list):
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_in_set",
                        kwargs={"columns": col_name, "set": _with_nulls_allowed(enum_values)},
                        source_description=f"enum: {enum_values} on {col_name}",
                    )
                )

            pattern = col_def.get("pattern")
            if pattern:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_regex",
                        kwargs={"columns": col_name, "pattern": pattern, "na_pass": True},
                        source_description=f"pattern: {pattern} on {col_name}",
                    )
                )

            for key, method in (("minimum", "col_vals_ge"), ("maximum", "col_vals_le")):
                if key in col_def:
                    total_constraints += 1
                    constraints.append(
                        MappedConstraint(
                            method=method,
                            kwargs={"columns": col_name, "value": col_def[key], "na_pass": True},
                            source_description=f"{key}: {col_def[key]} on {col_name}",
                        )
                    )

            # minLength / maxLength → col_vals_str_len (they're only for strings)
            lengths = {}
            if dtype == "String" or not logical_type:
                lengths = _length_constraints(col_name, col_def)
                total_constraints += len(lengths)
                constraints.extend(lengths.values())
            if any(key in col_def and key not in lengths for key in ("minLength", "maxLength")):
                total_constraints += 1
                warnings.append(
                    f"Column '{col_name}': minLength/maxLength constraints have no "
                    f"Pointblank equivalent — skipped."
                )

            # Column-level quality/checks (custom SodaCL etc.) → warnings
            checks = col_def.get("checks") or col_def.get("quality", [])
            if checks and isinstance(checks, list):
                for check in checks:
                    total_constraints += 1
                    warnings.append(
                        f"Column '{col_name}': custom check {check!r} — skipped "
                        f"(no automatic mapping)."
                    )

        if primary_key:
            for col_name in primary_key:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_not_null",
                        kwargs={"columns": col_name},
                        source_description=f"isPrimaryKey: true on {col_name} (not null)",
                    )
                )
            total_constraints += 1
            constraints.append(
                MappedConstraint(
                    method="rows_distinct",
                    kwargs={
                        "columns_subset": primary_key[0] if len(primary_key) == 1 else primary_key
                    },
                    source_description=f"isPrimaryKey: true on {primary_key} (unique)",
                )
            )

        return columns, constraints, warnings, total_constraints

    # ── export ───────────────────────────────────────────────────────────

    def _export_from_contract(self, contract: Any) -> dict[str, Any]:
        properties: list[dict[str, Any]] = []

        if contract.schema is not None and contract.schema.columns is not None:
            for col_name, col_dtype in contract.schema.columns:
                prop: dict[str, Any] = {"name": col_name}
                if col_dtype:
                    logical_type = _pb_dtype_to_odcs_type(str(col_dtype))
                    if logical_type is not None:
                        prop["logicalType"] = logical_type
                    prop["physicalType"] = str(col_dtype)
                properties.append(prop)

        prop_map = {p["name"]: p for p in properties}

        for step in contract.steps:
            kwargs = _exportable_kwargs(step.method, step.kwargs)
            if kwargs is not None:
                _apply_step_to_odcs_properties(step.method, kwargs, prop_map, properties)

        return _odcs_document(
            name=contract.name or "contract",
            version=contract.version,
            description=contract.description,
            properties=properties,
        )

    def _export_from_validate(self, validation: Any) -> dict[str, Any]:
        properties: list[dict[str, Any]] = []
        prop_map: dict[str, dict[str, Any]] = {}

        for step in validation.validation_info:
            method = step.assertion_type
            kwargs = _exportable_kwargs(method, _validate_step_kwargs(step))
            if kwargs is not None:
                _apply_step_to_odcs_properties(method, kwargs, prop_map, properties)

        return _odcs_document(
            name=validation.tbl_name or "validation",
            version=validation.version,
            description=None,
            properties=properties,
        )


def _is_odcs(data: dict[str, Any]) -> bool:
    if data.get("kind") == "DataContract":
        return True
    if "apiVersion" in data and ("dataset" in data or "schema" in data):
        return True
    return False


def _select_table(
    tables: list[dict[str, Any]], table_name: str | None, name_keys: tuple[str, ...]
) -> dict[str, Any]:
    if table_name is None:
        return tables[0]

    for table in tables:
        if any(table.get(key) == table_name for key in name_keys):
            return table

    available = [
        next((table[key] for key in name_keys if table.get(key)), "<unnamed>") for table in tables
    ]
    raise ValueError(f"Table '{table_name}' not found. Available: {available}")


def _quality_items(definition: dict[str, Any]) -> list[Any]:
    quality = definition.get("quality")
    return quality if isinstance(quality, list) else []


def _map_type_options(
    col_name: str,
    options: dict[str, Any],
    constraints: list[MappedConstraint],
    warnings: list[str],
) -> int:
    """Map the `logicalTypeOptions` of a property, and return the number of rules among them."""
    total = 0

    # In v3.0, `exclusiveMinimum` and `exclusiveMaximum` are booleans that make `minimum` and
    # `maximum` exclusive; in v3.1, they're bounds of their own
    for bound, exclusive_key, method, exclusive_method in (
        ("minimum", "exclusiveMinimum", "col_vals_ge", "col_vals_gt"),
        ("maximum", "exclusiveMaximum", "col_vals_le", "col_vals_lt"),
    ):
        exclusive = options.get(exclusive_key)
        if bound in options:
            total += 1
            key = method if exclusive is not True else exclusive_method
            constraints.append(
                MappedConstraint(
                    method=key,
                    kwargs={"columns": col_name, "value": options[bound], "na_pass": True},
                    source_description=f"{bound}: {options[bound]} on {col_name}",
                )
            )
        if exclusive is not None and not isinstance(exclusive, bool):
            total += 1
            constraints.append(
                MappedConstraint(
                    method=exclusive_method,
                    kwargs={"columns": col_name, "value": exclusive, "na_pass": True},
                    source_description=f"{exclusive_key}: {exclusive} on {col_name}",
                )
            )

    pattern = options.get("pattern")
    if pattern:
        total += 1
        constraints.append(
            MappedConstraint(
                method="col_vals_regex",
                kwargs={"columns": col_name, "pattern": pattern, "na_pass": True},
                source_description=f"pattern: {pattern} on {col_name}",
            )
        )

    for key in options:
        if key not in _ODCS_READ_OPTIONS and key not in _ODCS_NON_RULE_OPTIONS:
            total += 1
            warnings.append(
                f"Column '{col_name}': ODCS logicalTypeOptions '{key}' has no Pointblank "
                f"equivalent — skipped."
            )

    return total


def _allows_none(item: dict[str, Any]) -> bool:
    """Whether a quality rule has no operator, or one that lets no values be counted."""
    operators = {key: value for key, value in item.items() if key.startswith("must")}
    if not operators:
        return True
    if len(operators) > 1:
        return False
    ((operator, value),) = operators.items()
    if not _is_number(value):
        return False
    if operator in ("mustBe", "mustBeLessOrEqualTo"):
        return value == 0
    # Fewer than 1 is none for a count, but not for a percentage
    return operator == "mustBeLessThan" and value == 1 and item.get("unit") != "percent"


def _quality_rule(item: Any) -> str | None:
    """The name of a library quality rule (`rule:` in v3.0, `metric:` in v3.1), if it is one."""
    if not isinstance(item, dict) or item.get("type", "library") != "library":
        return None
    rule = item.get("rule") or item.get("metric")
    return rule if isinstance(rule, str) else None


def _map_property_quality(
    col_name: str, item: Any, constraints: list[MappedConstraint], warnings: list[str]
) -> None:
    rule = _quality_rule(item)
    if rule is not None and _allows_none(item):
        arguments = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
        values = item.get("validValues", arguments.get("validValues"))

        if rule in _ODCS_VALID_VALUES_RULES and isinstance(values, list) and values:
            # The rule is for the values that are there, so nulls pass
            constraints.append(
                MappedConstraint(
                    method="col_vals_in_set",
                    kwargs={"columns": col_name, "set": _with_nulls_allowed(values)},
                    source_description=f"quality: {rule} {values} on {col_name}",
                )
            )
            return
        if rule in _ODCS_NULL_RULES:
            constraints.append(
                MappedConstraint(
                    method="col_vals_not_null",
                    kwargs={"columns": col_name},
                    source_description=f"quality: {rule} on {col_name}",
                )
            )
            return
        if rule in _ODCS_DUPLICATE_RULES:
            constraints.append(
                MappedConstraint(
                    method="rows_distinct",
                    kwargs={"columns_subset": col_name},
                    source_description=f"quality: {rule} on {col_name}",
                )
            )
            return

    warnings.append(
        f"Column '{col_name}': ODCS quality rule {item!r} has no Pointblank equivalent — skipped."
    )


def _map_table_quality(item: Any, constraints: list[MappedConstraint], warnings: list[str]) -> None:
    rule = _quality_rule(item)
    if rule in _ODCS_DUPLICATE_RULES and _allows_none(item):
        arguments = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
        subset = arguments.get("properties")
        if isinstance(subset, list) and subset and all(isinstance(c, str) for c in subset):
            kwargs: dict[str, Any] = {"columns_subset": subset}
        else:
            kwargs = {}
        constraints.append(
            MappedConstraint(
                method="rows_distinct",
                kwargs=kwargs,
                source_description=f"quality: {rule} on the table",
            )
        )
        return

    warnings.append(
        f"ODCS quality rule {item!r} for the table has no Pointblank equivalent — skipped."
    )


def _odcs_document(
    name: str, version: str | None, description: str | None, properties: list[dict[str, Any]]
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "apiVersion": "v3.0.2",
        "kind": "DataContract",
        "id": name,
        "name": name,
        "version": version or "1.0.0",
        "status": "active",
    }
    if description:
        doc["description"] = {"purpose": description}
    doc["schema"] = [{"name": name, "logicalType": "object", "properties": properties}]
    return doc


def _pb_dtype_to_odcs_type(dtype: str) -> str | None:
    kind = _dtype_kind(dtype)
    return _ODCS_LOGICAL_TYPES.get(kind) if kind is not None else None


def _tighten_odcs_bound(options: dict[str, Any], keyword: str, value: Any, inclusive: bool) -> None:
    """
    Write the `minimum` or `maximum` that a step sets, unless an earlier step has set a stricter
    one. In ODCS v3.0, a second option says whether the bound is exclusive.
    """
    exclusive_key = f"exclusive{keyword.capitalize()}"
    if keyword in options:
        earlier = options[keyword]
        if earlier > value if keyword == "minimum" else earlier < value:
            return
        # (of two equal bounds, the exclusive one is stricter)
        if earlier == value and exclusive_key in options:
            return

    options[keyword] = value
    options.pop(exclusive_key, None)
    if not inclusive:
        options[exclusive_key] = True


def _apply_step_to_odcs_properties(
    method: str,
    kwargs: dict[str, Any],
    prop_map: dict[str, dict[str, Any]],
    properties: list[dict[str, Any]],
) -> None:
    col_list = _step_columns(kwargs)
    # ODCS v3.0 has no rule for the values of several columns being distinct together
    if col_list is None or (method == "rows_distinct" and len(col_list) > 1):
        return

    for col in col_list:
        if col not in prop_map:
            prop: dict[str, Any] = {"name": col}
            properties.append(prop)
            prop_map[col] = prop

        prop = prop_map[col]
        options: dict[str, Any] = prop.get("logicalTypeOptions", {})

        if method == "col_vals_not_null":
            prop["required"] = True
        elif method == "rows_distinct":
            prop["unique"] = True
        elif method == "col_vals_in_set" and "set" in kwargs:
            prop.setdefault("quality", []).append(
                {"type": "library", "rule": "validValues", "validValues": kwargs["set"]}
            )
        elif method == "col_vals_regex" and "pattern" in kwargs:
            options["pattern"] = kwargs["pattern"]
        elif method == "col_vals_str_len":
            _set_lengths(options, kwargs)
        elif method in ("col_vals_ge", "col_vals_gt") and "value" in kwargs:
            _tighten_odcs_bound(options, "minimum", kwargs["value"], method == "col_vals_ge")
        elif method in ("col_vals_le", "col_vals_lt") and "value" in kwargs:
            _tighten_odcs_bound(options, "maximum", kwargs["value"], method == "col_vals_le")
        elif method == "col_vals_between" and "left" in kwargs and "right" in kwargs:
            left_inclusive, right_inclusive = kwargs.get("inclusive", (True, True))
            _tighten_odcs_bound(options, "minimum", kwargs["left"], left_inclusive)
            _tighten_odcs_bound(options, "maximum", kwargs["right"], right_inclusive)

        if options:
            prop["logicalTypeOptions"] = options
