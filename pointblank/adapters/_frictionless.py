from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

from pointblank._utils import _match_whole_pattern
from pointblank.adapters._base import ContractAdapter, ContractImport, MappedConstraint
from pointblank.adapters._common import (
    _deduplicated,
    _dtype_kind,
    _exportable_kwargs,
    _length_constraints,
    _set_lengths,
    _step_columns,
    _tighten_bound,
    _validate_step_kwargs,
    _with_nulls_allowed,
)
from pointblank.adapters._registry import register_adapter

# Mapping from Frictionless field types to Pointblank/Narwhals dtype strings
_FRICTIONLESS_TYPE_MAP: dict[str, str | None] = {
    "integer": "Int64",
    "number": "Float64",
    "string": "String",
    "boolean": "Boolean",
    "date": "Date",
    "datetime": "Datetime",
    "time": "Time",
    "duration": "Duration",
    "year": "Int64",
    "yearmonth": "String",
    "object": "String",
    "array": "String",
    "geopoint": "String",
    "geojson": "String",
    "any": None,
}

# The bounds among the field constraints, and their checks
_FRICTIONLESS_BOUNDS = {
    "minimum": "col_vals_ge",
    "maximum": "col_vals_le",
    "exclusiveMinimum": "col_vals_gt",
    "exclusiveMaximum": "col_vals_lt",
}

# The formats of a `string` field with a `col_vals_within_spec()` spec
_FRICTIONLESS_FORMAT_MAP: dict[str, str] = {
    "email": "email",
    "uri": "url",
}

# The field constraints that are read; any other one produces a warning
_FRICTIONLESS_READ_CONSTRAINTS = frozenset(
    {"required", "unique", "enum", "pattern", *_FRICTIONLESS_BOUNDS}
)


@register_adapter("frictionless")
class FrictionlessAdapter(ContractAdapter):
    """Adapter for Frictionless Data Table Schema.

    Supports import from Frictionless Table Schema (standalone or within a Data Resource or Data
    Package descriptor), and export back to Table Schema format.

    Take a look at https://specs.frictionlessdata.io/table-schema/ for the specification details.
    """

    format_name = "frictionless"
    file_extensions = [".resource.json", ".datapackage.json"]
    supports_import = True
    supports_export = True

    @staticmethod
    def detect(source: Any) -> bool:
        """Detect if the source is a Frictionless Table Schema, Data Resource, or Data Package."""
        if isinstance(source, dict):
            return _is_frictionless(source)

        if isinstance(source, str):
            path = Path(source)
            if path.suffix == ".json" and path.exists():
                try:
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                    return isinstance(data, dict) and _is_frictionless(data)
                except (json.JSONDecodeError, OSError):
                    return False

        return False

    def import_contract(self, source: Any, **kwargs: Any) -> ContractImport:
        """Import a Frictionless Table Schema, Data Resource, or Data Package.

        Parameters
        ----------
        source
            A file path (str) to a JSON file, or a dict with the schema content.
        resource
            For Data Packages with multiple resources, the name or index of the resource to import.
            Defaults to the first resource.
        **kwargs
            Additional options (e.g., `resource="my_table"`).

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
                raise FileNotFoundError(f"Frictionless schema file not found: {source}")
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
        elif isinstance(source, dict):
            doc = source
        else:
            raise TypeError(
                f"Frictionless source must be a file path (str) or dict, "
                f"got {type(source).__name__}"
            )

        # If it's a Data Package or a Data Resource, extract the Table Schema from it
        table_schema = self._extract_table_schema(doc, source_path=source_path, **kwargs)

        return self._parse_table_schema(table_schema, source_path=source_path)

    def export_contract(
        self,
        validation_or_contract: Any,
        destination: str | None = None,
        **kwargs: Any,
    ) -> str | dict[str, Any]:
        """Export a Validate or Contract to Frictionless Table Schema format.

        Parameters
        ----------
        validation_or_contract
            A `Validate` or `Contract` object.
        destination
            Optional file path to write the Table Schema JSON.
        **kwargs
            Not currently used.

        Returns
        -------
        dict
            The Frictionless Table Schema as a dict.
        """
        from pointblank.contract import Contract
        from pointblank.validate import Validate

        if isinstance(validation_or_contract, Contract):
            table_schema = self._export_from_contract(validation_or_contract)
        elif isinstance(validation_or_contract, Validate):
            table_schema = self._export_from_validate(validation_or_contract)
        else:
            raise TypeError(
                f"Expected a Validate or Contract object, "
                f"got {type(validation_or_contract).__name__}"
            )

        if destination is not None:
            path = Path(destination)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(table_schema, f, indent=2)

        return table_schema

    def _extract_table_schema(
        self, doc: dict[str, Any], source_path: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Extract the Table Schema from a Data Package, a Data Resource, or standalone schema."""
        # If it's already a Table Schema (has "fields")
        if "fields" in doc and isinstance(doc["fields"], list):
            return doc

        # If it's a Data Package (has "resources")
        if "resources" in doc:
            resources = doc["resources"]
            if not resources:
                raise ValueError("Data Package has no resources.")

            resource_key = kwargs.get("resource")

            if resource_key is None:
                # Use first resource
                resource = resources[0]
            elif isinstance(resource_key, int):
                if resource_key >= len(resources):
                    raise IndexError(
                        f"Resource index {resource_key} out of range "
                        f"(package has {len(resources)} resources)."
                    )
                resource = resources[resource_key]
            elif isinstance(resource_key, str):
                # Find by name
                resource = None
                for r in resources:
                    if r.get("name") == resource_key:
                        resource = r
                        break
                if resource is None:
                    available = [r.get("name", f"<index {i}>") for i, r in enumerate(resources)]
                    raise ValueError(f"Resource '{resource_key}' not found. Available: {available}")
            else:
                raise TypeError(f"resource must be str or int, got {type(resource_key).__name__}")

            return _resource_schema(resource, source_path)

        # If it's a Data Resource (has a "schema"), as in a `.resource.json` file
        if "schema" in doc:
            return _resource_schema(doc, source_path)

        raise ValueError(
            "Document is neither a Table Schema (no 'fields'), a Data Package (no 'resources'), nor a "
            "Data Resource (no 'schema')."
        )

    def _parse_table_schema(
        self, table_schema: dict[str, Any], source_path: str | None = None
    ) -> ContractImport:
        """Parse a Frictionless Table Schema dict into a ContractImport."""
        columns: list[tuple[str, str | list[str] | None]] = []
        constraints: list[MappedConstraint] = []
        warnings: list[str] = []
        metadata: dict[str, Any] = {}

        fields = table_schema.get("fields", [])
        primary_key = table_schema.get("primaryKey", [])
        if isinstance(primary_key, str):
            primary_key = [primary_key]

        # Metadata
        if "description" in table_schema:
            metadata["description"] = table_schema["description"]

        total_constraints = 0

        for field_def in fields:
            field_name = field_def.get("name", "")
            field_type = field_def.get("type", "any")
            dtype = _FRICTIONLESS_TYPE_MAP.get(field_type)

            columns.append((field_name, dtype))

            # Constraints (other than `required`, they don't apply to a missing value, so the
            # checks made from them let nulls pass)
            field_constraints = field_def.get("constraints", {})

            # required
            if field_constraints.get("required", False):
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_not_null",
                        kwargs={"columns": field_name},
                        source_description=f"constraints.required: {field_name}",
                    )
                )

            # unique
            if field_constraints.get("unique", False):
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="rows_distinct",
                        kwargs={"columns_subset": field_name},
                        source_description=f"constraints.unique: {field_name}",
                    )
                )

            # minimum, maximum, exclusiveMinimum, exclusiveMaximum
            for key, method in _FRICTIONLESS_BOUNDS.items():
                if key in field_constraints:
                    total_constraints += 1
                    constraints.append(
                        MappedConstraint(
                            method=method,
                            kwargs={
                                "columns": field_name,
                                "value": field_constraints[key],
                                "na_pass": True,
                            },
                            source_description=f"constraints.{key}: {field_constraints[key]}",
                        )
                    )

            # enum
            if "enum" in field_constraints:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_in_set",
                        kwargs={
                            "columns": field_name,
                            "set": _with_nulls_allowed(list(field_constraints["enum"])),
                        },
                        source_description=f"constraints.enum: {field_constraints['enum']}",
                    )
                )

            # pattern (which has to match the whole value)
            if "pattern" in field_constraints:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_regex",
                        kwargs={
                            "columns": field_name,
                            "pattern": _match_whole_pattern(field_constraints["pattern"]),
                            "na_pass": True,
                        },
                        source_description=f"constraints.pattern: {field_constraints['pattern']}",
                    )
                )

            # categories (plain values, or objects with a `value` and a `label`)
            if field_def.get("categories"):
                categories = [
                    category.get("value") if isinstance(category, dict) else category
                    for category in field_def["categories"]
                ]
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_in_set",
                        kwargs={"columns": field_name, "set": _with_nulls_allowed(categories)},
                        source_description=f"categories: {categories}",
                    )
                )

            # format of a string (for other types it's how the values are written in the file)
            field_format = field_def.get("format", "default")
            if field_type == "string" and field_format != "default":
                total_constraints += 1
                spec = _FRICTIONLESS_FORMAT_MAP.get(field_format)
                if spec:
                    constraints.append(
                        MappedConstraint(
                            method="col_vals_within_spec",
                            kwargs={"columns": field_name, "spec": spec, "na_pass": True},
                            source_description=f"format: {field_format}",
                        )
                    )
                else:
                    warnings.append(
                        f"Column '{field_name}': Frictionless format '{field_format}' has no "
                        f"Pointblank equivalent — skipped."
                    )

            # minLength, maxLength (which can also be for the number of items of a list)
            lengths = {}
            if field_type in ("string", "any"):
                lengths = _length_constraints(field_name, field_constraints)
                total_constraints += len(lengths)
                constraints.extend(lengths.values())

            # Any other constraint (such as `jsonSchema`)
            for key in field_constraints:
                if key not in _FRICTIONLESS_READ_CONSTRAINTS and key not in lengths:
                    total_constraints += 1
                    warnings.append(
                        f"Column '{field_name}': Frictionless constraint '{key}' has no "
                        f"Pointblank equivalent — skipped."
                    )

        # Primary key -> not_null + distinct
        if primary_key:
            for pk_col in primary_key:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_not_null",
                        kwargs={"columns": pk_col},
                        source_description=f"primaryKey: {pk_col} (not null)",
                    )
                )
            total_constraints += 1
            if len(primary_key) == 1:
                constraints.append(
                    MappedConstraint(
                        method="rows_distinct",
                        kwargs={"columns_subset": primary_key[0]},
                        source_description=f"primaryKey: {primary_key[0]} (unique)",
                    )
                )
            else:
                constraints.append(
                    MappedConstraint(
                        method="rows_distinct",
                        kwargs={"columns_subset": primary_key},
                        source_description=f"primaryKey: {primary_key} (composite unique)",
                    )
                )

        # Unique keys -> distinct
        for unique_key in table_schema.get("uniqueKeys", []):
            total_constraints += 1
            constraints.append(
                MappedConstraint(
                    method="rows_distinct",
                    kwargs={
                        "columns_subset": unique_key[0] if len(unique_key) == 1 else unique_key
                    },
                    source_description=f"uniqueKeys: {', '.join(unique_key)}",
                )
            )

        # Foreign keys -> warnings (cross-table not supported yet)
        foreign_keys = table_schema.get("foreignKeys", [])
        for fk in foreign_keys:
            total_constraints += 1
            warnings.append(
                f"Foreign key constraint skipped (cross-table validation not supported): "
                f"{fk.get('fields', '?')} → {fk.get('reference', {}).get('resource', '?')}."
                f"{fk.get('reference', {}).get('fields', '?')}"
            )

        # Calculate coverage
        coverage = 1.0
        if total_constraints > 0:
            mapped_count = total_constraints - len(warnings)
            coverage = mapped_count / total_constraints

        return ContractImport(
            source_format="frictionless",
            source_path=source_path,
            source_version=None,
            columns=columns,
            constraints=_deduplicated(constraints),
            metadata=metadata,
            warnings=warnings,
            coverage=coverage,
        )

    def _export_from_contract(self, contract: Any) -> dict[str, Any]:
        """Export a Contract to Frictionless Table Schema."""
        fields: list[dict[str, Any]] = []

        # Build fields from schema
        if contract.schema is not None and contract.schema.columns is not None:
            for col_name, col_dtype in contract.schema.columns:
                field_def: dict[str, Any] = {"name": col_name}
                if col_dtype:
                    fl_type = _pb_dtype_to_frictionless_type(str(col_dtype))
                    if fl_type:
                        field_def["type"] = fl_type
                fields.append(field_def)

        # Apply step constraints
        field_map = {f["name"]: f for f in fields}
        for step in contract.steps:
            kwargs = _exportable_kwargs(step.method, step.kwargs)
            if kwargs is not None:
                _apply_step_to_fields(step.method, kwargs, field_map, fields)

        table_schema: dict[str, Any] = {"fields": fields}
        return table_schema

    def _export_from_validate(self, validation: Any) -> dict[str, Any]:
        """Export a Validate to Frictionless Table Schema (best-effort)."""
        fields: list[dict[str, Any]] = []
        field_map: dict[str, dict[str, Any]] = {}

        for step in validation.validation_info:
            method = step.assertion_type
            kwargs = _exportable_kwargs(method, _validate_step_kwargs(step))
            if kwargs is not None:
                _apply_step_to_fields(method, kwargs, field_map, fields)

        return {"fields": fields}


def _is_frictionless(data: dict[str, Any]) -> bool:
    # A Table Schema has "fields", a Data Package has "resources", and a Data Resource has a Table
    # Schema in its "schema" (or the path of its file, along with the "path" or "data" of the table)
    if isinstance(data.get("fields"), list) or "resources" in data:
        return True
    schema = data.get("schema")
    if isinstance(schema, str):
        return "path" in data or "data" in data
    return isinstance(schema, dict) and isinstance(schema.get("fields"), list)


def _resource_schema(resource: dict[str, Any], source_path: str | None) -> dict[str, Any]:
    """Get the Table Schema of a Data Resource, which can be in a file of its own."""
    schema = resource.get("schema", {})

    if isinstance(schema, str):
        if "://" in schema:
            raise ValueError(
                f"The schema of the resource is a URL ({schema!r}), which isn't downloaded. Save "
                f"the Table Schema in a file and import that."
            )
        # The path is relative to the folder of the document (and can't lead out of it)
        relative_path = PurePosixPath(schema)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(
                f"The path of a resource's schema must be relative and within its folder, not "
                f"{schema!r}."
            )
        path = Path(source_path).parent / schema if source_path is not None else Path(schema)
        if not path.is_file():
            raise FileNotFoundError(f"The file of the resource's schema was not found: {path}")
        with open(path, encoding="utf-8") as f:
            schema = json.load(f)

    if "fields" not in schema:
        raise ValueError(f"Resource has no 'schema.fields'. Got keys: {list(schema.keys())}")
    return schema


def _pb_dtype_to_frictionless_type(dtype: str) -> str | None:
    """Map a Pointblank/Narwhals dtype to a Frictionless field type."""
    # Each kind of value has a Frictionless type of the same name
    return _dtype_kind(dtype)


def _apply_step_to_fields(
    method: str,
    kwargs: dict[str, Any],
    field_map: dict[str, dict[str, Any]],
    fields: list[dict[str, Any]],
) -> None:
    """Apply a validation step to Frictionless field definitions."""
    col_list = _step_columns(kwargs)
    if col_list is None:
        return

    for col in col_list:
        if col not in field_map:
            field_def: dict[str, Any] = {"name": col}
            fields.append(field_def)
            field_map[col] = field_def

        field_def = field_map[col]
        if "constraints" not in field_def:
            field_def["constraints"] = {}

        constraints = field_def["constraints"]

        if method == "col_vals_not_null":
            constraints["required"] = True
        elif method == "rows_distinct":
            # Values of several columns that are distinct together aren't each unique
            if len(col_list) == 1:
                constraints["unique"] = True
        elif method in _EXPORT_BOUNDS and "value" in kwargs:
            _tighten_bound(constraints, _EXPORT_BOUNDS[method], kwargs["value"])
        elif method == "col_vals_between":
            # A bound that isn't inclusive is an exclusive one (as in Table Schema v2)
            include_left, include_right = kwargs.get("inclusive", (True, True))
            if "left" in kwargs:
                keyword = "minimum" if include_left else "exclusiveMinimum"
                _tighten_bound(constraints, keyword, kwargs["left"])
            if "right" in kwargs:
                keyword = "maximum" if include_right else "exclusiveMaximum"
                _tighten_bound(constraints, keyword, kwargs["right"])
        elif method == "col_vals_in_set" and "set" in kwargs:
            constraints["enum"] = kwargs["set"]
        elif method == "col_vals_regex" and "pattern" in kwargs:
            constraints["pattern"] = _match_whole_pattern(kwargs["pattern"], search=True)
        elif method == "col_vals_str_len":
            _set_lengths(constraints, kwargs)


# The constraint for the bound of each comparison
_EXPORT_BOUNDS = {method: key for key, method in _FRICTIONLESS_BOUNDS.items()}
