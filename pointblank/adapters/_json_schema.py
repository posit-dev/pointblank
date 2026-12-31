from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pointblank.adapters._base import ContractAdapter, ContractImport, MappedConstraint
from pointblank.adapters._common import (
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

# Mapping from JSON Schema types to Pointblank/Narwhals dtype strings
_JSON_SCHEMA_TYPE_MAP: dict[str, str] = {
    "integer": "Int64",
    "number": "Float64",
    "string": "String",
    "boolean": "Boolean",
}

# Mapping from JSON Schema "format" to `col_vals_within_spec()` specs (there's none for
# `uri-reference`, since a relative reference such as `/images/logo.png` isn't a URL)
_JSON_SCHEMA_FORMAT_MAP: dict[str, str] = {
    "email": "email",
    "uri": "url",
    "ipv4": "ipv4",
    "ipv6": "ipv6",
}

# The keywords of a property's schema that are read (the ones mapped to checks, and annotations
# that don't constrain values); any other keyword produces a warning
_JSON_SCHEMA_READ_KEYWORDS = frozenset(
    {
        "type",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "enum",
        "pattern",
        "format",
        "const",
        "title",
        "description",
        "default",
        "examples",
        "deprecated",
        "readOnly",
        "writeOnly",
        "$comment",
        "$id",
        "$anchor",
        "$schema",
        "contentMediaType",
        "contentEncoding",
    }
)

# Keywords of the schema for the table or its rows that are read, or that don't check anything. The
# check of the column schema doesn't allow other columns, as with `additionalProperties: false`.
_JSON_SCHEMA_TABLE_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "items",
        "additionalProperties",
        "title",
        "description",
        "default",
        "examples",
        "deprecated",
        "readOnly",
        "writeOnly",
        "$comment",
        "$id",
        "$anchor",
        "$schema",
        "$defs",
        "definitions",
    }
)


@register_adapter("json_schema")
class JSONSchemaAdapter(ContractAdapter):
    """Adapter for JSON Schema (Draft 2020-12 and earlier drafts).

    Supports import from JSON Schema files or dicts, and export of Pointblank validations back to
    JSON Schema format.
    """

    format_name = "json_schema"
    file_extensions = [".schema.json"]
    supports_import = True
    supports_export = True

    @staticmethod
    def detect(source: Any) -> bool:
        """Detect if the source is a JSON Schema document."""
        if isinstance(source, dict):
            return _is_json_schema(source)

        if isinstance(source, str):
            path = Path(source)
            if path.suffix == ".json" and path.exists():
                try:
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                    return _is_json_schema(data)
                except (json.JSONDecodeError, OSError):
                    return False

        return False

    def import_contract(self, source: Any, **kwargs: Any) -> ContractImport:
        """Import a JSON Schema document into a ContractImport.

        Parameters
        ----------
        source
            A file path (str) to a .json file, or a dict with the schema content.
        **kwargs
            Not currently used.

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
                raise FileNotFoundError(f"JSON Schema file not found: {source}")
            with open(path, encoding="utf-8") as f:
                schema_doc = json.load(f)
        elif isinstance(source, dict):
            schema_doc = source
        else:
            raise TypeError(
                f"JSON Schema source must be a file path (str) or dict, got {type(source).__name__}"
            )

        return self._parse_schema(schema_doc, source_path=source_path)

    def export_contract(
        self,
        validation_or_contract: Any,
        destination: str | None = None,
        **kwargs: Any,
    ) -> str | dict[str, Any]:
        """Export a Validate or Contract to JSON Schema format.

        Parameters
        ----------
        validation_or_contract
            A `Validate` or `Contract` object.
        destination
            Optional file path to write the JSON Schema.
        **kwargs
            Not currently used.

        Returns
        -------
        dict
            The JSON Schema document as a dict.
        """
        from pointblank.contract import Contract
        from pointblank.validate import Validate

        if isinstance(validation_or_contract, Contract):
            schema_doc = self._export_from_contract(validation_or_contract)
        elif isinstance(validation_or_contract, Validate):
            schema_doc = self._export_from_validate(validation_or_contract)
        else:
            raise TypeError(
                f"Expected a Validate or Contract object, got {type(validation_or_contract).__name__}"
            )

        if destination is not None:
            path = Path(destination)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(schema_doc, f, indent=2)

        return schema_doc

    def _parse_schema(
        self, schema_doc: dict[str, Any], source_path: str | None = None
    ) -> ContractImport:
        """Parse a JSON Schema dict into a ContractImport."""
        columns: list[tuple[str, str | list[str] | None]] = []
        constraints: list[MappedConstraint] = []
        warnings: list[str] = []
        metadata: dict[str, Any] = {}

        # The schema is for a row of the table or, if it's for an array, its `items` are the rows
        row_schema = schema_doc
        if "properties" not in schema_doc and isinstance(schema_doc.get("items"), dict):
            row_schema = schema_doc["items"]

        # Extract metadata
        for key in ("title", "description"):
            if key in schema_doc or key in row_schema:
                metadata[key] = schema_doc.get(key, row_schema.get(key))

        # Detect schema version
        source_version = schema_doc.get("$schema")

        # Extract properties (the main column definitions)
        properties = dict(row_schema.get("properties") or {})
        required_fields = row_schema.get("required") or []
        if isinstance(required_fields, str):
            # A single name, rather than a list of them
            required_fields = [required_fields]
        for prop_name in required_fields:
            # A property can be required without having a schema, so any value is valid
            properties.setdefault(prop_name, True)

        total_constraints = 0

        # The keywords for the table or its rows as a whole (such as `minItems` or `allOf`)
        for schema in [schema_doc] if row_schema is schema_doc else [schema_doc, row_schema]:
            for keyword in schema:
                # The `items` are read only when they're the schema of the rows (not a list of
                # schemas, or the items of a row)
                read = keyword != "items" or schema is not row_schema
                if keyword not in _JSON_SCHEMA_TABLE_KEYWORDS or not read:
                    total_constraints += 1
                    warnings.append(
                        f"JSON Schema keyword '{keyword}' has no Pointblank equivalent — skipped."
                    )

        for prop_name, prop_schema in properties.items():
            # A property's schema can be `true` (any value) or `false` (no value at all)
            if not isinstance(prop_schema, dict):
                columns.append((prop_name, None))
                if prop_schema is False:
                    total_constraints += 1
                    warnings.append(
                        f"Column '{prop_name}': the schema `false` (no value is valid) has no "
                        f"Pointblank equivalent — skipped."
                    )
                if prop_name in required_fields:
                    total_constraints += 1
                    constraints.append(_required_constraint(prop_name))
                continue

            prop_schema, nullable = _unwrap_nullable(prop_schema)

            # Determine dtype from type
            prop_type = prop_schema.get("type")
            dtype = None
            if isinstance(prop_type, str):
                dtype = _JSON_SCHEMA_TYPE_MAP.get(prop_type)
                nullable = nullable or prop_type == "null"
            elif isinstance(prop_type, list):
                # Union type like ["string", "null"]: a column of any of the non-null types is
                # valid, so several types become a list of dtypes, any of which the column can
                # have (e.g., `["Int64", "Float64"]` for `["integer", "number"]`)
                non_null = list(dict.fromkeys(t for t in prop_type if t != "null"))
                dtypes = [_JSON_SCHEMA_TYPE_MAP.get(t) for t in non_null]
                known = [d for d in dtypes if d is not None]
                if len(dtypes) == 1:
                    dtype = dtypes[0]
                elif dtypes and len(known) == len(dtypes):
                    dtype = known
                elif dtypes:
                    total_constraints += 1
                    warnings.append(
                        f"Column '{prop_name}': JSON Schema type {prop_type} allows a type with no "
                        f"Pointblank dtype, so the type of the column isn't checked."
                    )
                nullable = nullable or "null" in prop_type

            columns.append((prop_name, dtype))

            # Required fields -> col_vals_not_null (a required property can still be null if its
            # type allows it)
            if prop_name in required_fields and not nullable:
                total_constraints += 1
                constraints.append(_required_constraint(prop_name))

            # The other keywords don't apply when there's no value, so the checks made from them
            # let nulls pass (a null is caught by the `required` check, if there is one)

            # minimum -> col_vals_ge, or col_vals_gt with a draft-4 `exclusiveMinimum: true`
            # (and the same for maximum)
            for bound, inclusive_method, exclusive_method in (
                ("minimum", "col_vals_ge", "col_vals_gt"),
                ("maximum", "col_vals_le", "col_vals_lt"),
            ):
                exclusive_key = f"exclusive{bound.capitalize()}"
                exclusive = prop_schema.get(exclusive_key)
                if bound in prop_schema:
                    total_constraints += 1
                    method = exclusive_method if exclusive is True else inclusive_method
                    description = f"{bound}: {prop_schema[bound]}"
                    if exclusive is True:
                        description += f" ({exclusive_key}: true)"
                    constraints.append(
                        MappedConstraint(
                            method=method,
                            kwargs={
                                "columns": prop_name,
                                "value": prop_schema[bound],
                                "na_pass": True,
                            },
                            source_description=description,
                        )
                    )
                # exclusiveMinimum -> col_vals_gt, exclusiveMaximum -> col_vals_lt
                if exclusive_key in prop_schema and not isinstance(exclusive, bool):
                    total_constraints += 1
                    constraints.append(
                        MappedConstraint(
                            method=exclusive_method,
                            kwargs={"columns": prop_name, "value": exclusive, "na_pass": True},
                            source_description=f"{exclusive_key}: {exclusive}",
                        )
                    )

            # enum -> col_vals_in_set
            if "enum" in prop_schema:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_in_set",
                        kwargs={
                            "columns": prop_name,
                            "set": _with_nulls_allowed(list(prop_schema["enum"])),
                        },
                        source_description=f"enum: {prop_schema['enum']}",
                    )
                )

            # pattern -> col_vals_regex
            if "pattern" in prop_schema:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_regex",
                        kwargs={
                            "columns": prop_name,
                            "pattern": prop_schema["pattern"],
                            "na_pass": True,
                        },
                        source_description=f"pattern: {prop_schema['pattern']}",
                    )
                )

            # format -> col_vals_within_spec (where applicable)
            if "format" in prop_schema:
                fmt = prop_schema["format"]
                spec = _JSON_SCHEMA_FORMAT_MAP.get(fmt)
                if spec:
                    total_constraints += 1
                    constraints.append(
                        MappedConstraint(
                            method="col_vals_within_spec",
                            kwargs={"columns": prop_name, "spec": spec, "na_pass": True},
                            source_description=f"format: {fmt}",
                        )
                    )
                else:
                    total_constraints += 1
                    warnings.append(
                        f"Column '{prop_name}': JSON Schema format '{fmt}' has no "
                        f"Pointblank equivalent — skipped."
                    )

            # const -> col_vals_eq
            if "const" in prop_schema:
                total_constraints += 1
                constraints.append(
                    MappedConstraint(
                        method="col_vals_eq",
                        kwargs={
                            "columns": prop_name,
                            "value": prop_schema["const"],
                            "na_pass": True,
                        },
                        source_description=f"const: {prop_schema['const']}",
                    )
                )

            # minLength, maxLength -> col_vals_str_len (they're only for strings)
            lengths = {}
            if prop_type is None or dtype == "String":
                lengths = _length_constraints(prop_name, prop_schema)
                total_constraints += len(lengths)
                constraints.extend(lengths.values())

            # Any other keyword that constrains values (such as `multipleOf`)
            for keyword in prop_schema:
                if keyword not in _JSON_SCHEMA_READ_KEYWORDS and keyword not in lengths:
                    total_constraints += 1
                    warnings.append(
                        f"Column '{prop_name}': JSON Schema keyword '{keyword}' has no "
                        f"Pointblank equivalent — skipped."
                    )

        # Calculate coverage
        coverage = 1.0
        if total_constraints > 0:
            mapped_count = total_constraints - len(warnings)
            coverage = mapped_count / total_constraints

        return ContractImport(
            source_format="json_schema",
            source_path=source_path,
            source_version=source_version,
            columns=columns,
            constraints=constraints,
            metadata=metadata,
            warnings=warnings,
            coverage=coverage,
        )

    def _export_from_contract(self, contract: Any) -> dict[str, Any]:
        """Export a Contract object to JSON Schema."""

        schema_doc: dict[str, Any] = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "title": contract.name,
        }

        if contract.description:
            schema_doc["description"] = contract.description

        properties: dict[str, Any] = {}
        required: list[str] = []

        # From the contract's Schema
        if contract.schema is not None and contract.schema.columns is not None:
            for col_name, col_dtype in contract.schema.columns:
                prop: dict[str, Any] = {}
                if col_dtype:
                    # (a list of dtypes, any of which the column can have, is a list of types)
                    dtypes = col_dtype if isinstance(col_dtype, list) else [col_dtype]
                    json_types = list(dict.fromkeys(_pb_dtype_to_json_type(str(d)) for d in dtypes))
                    if None not in json_types:
                        prop["type"] = json_types[0] if len(json_types) == 1 else json_types
                properties[col_name] = prop

        # From the contract's Steps
        for step in contract.steps:
            kwargs = _exportable_kwargs(step.method, step.kwargs)
            if kwargs is not None:
                _apply_step_to_properties(step.method, kwargs, properties, required)

        if properties:
            schema_doc["properties"] = properties
        if required:
            schema_doc["required"] = required

        return schema_doc

    def _export_from_validate(self, validation: Any) -> dict[str, Any]:
        """Export a Validate object to JSON Schema.

        This is a best-effort export. It scans the validation steps and maps them back to JSON
        Schema constraints where possible.
        """
        schema_doc: dict[str, Any] = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
        }

        if validation.tbl_name:
            schema_doc["title"] = validation.tbl_name

        properties: dict[str, Any] = {}
        required: list[str] = []

        # Walk through validation steps
        for step in validation.validation_info:
            method = step.assertion_type
            kwargs = _exportable_kwargs(method, _validate_step_kwargs(step))
            if kwargs is not None:
                _apply_step_to_properties(method, kwargs, properties, required)

        if properties:
            schema_doc["properties"] = properties
        if required:
            schema_doc["required"] = required

        return schema_doc


def _is_json_schema(data: dict[str, Any]) -> bool:
    # The `type` is "object" with `properties`, or "array" with `items`
    return "$schema" in data or ("type" in data and ("properties" in data or "items" in data))


def _required_constraint(prop_name: str) -> MappedConstraint:
    return MappedConstraint(
        method="col_vals_not_null",
        kwargs={"columns": prop_name},
        source_description=f"required field: {prop_name}",
    )


def _unwrap_nullable(prop_schema: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """A property's schema without an `anyOf`/`oneOf` that only allows null besides it.

    Such a schema (as for an optional field, e.g., `{"anyOf": [{"type": "integer"}, {"type":
    "null"}]}`) is returned as the schema of the values that aren't null, and whether null is
    allowed.
    """
    for keyword in ("anyOf", "oneOf"):
        options = prop_schema.get(keyword)
        if not isinstance(options, list) or not all(isinstance(o, dict) for o in options):
            continue
        values = [o for o in options if o != {"type": "null"}]
        if len(values) == 1 and len(options) > 1:
            rest = {key: value for key, value in prop_schema.items() if key != keyword}
            return {**values[0], **rest}, True
    return prop_schema, False


def _pb_dtype_to_json_type(dtype: str) -> str | None:
    """Map a Pointblank/Narwhals dtype string to a JSON Schema type."""
    kind = _dtype_kind(dtype)
    return kind if kind in ("integer", "number", "string", "boolean") else None


def _apply_step_to_properties(
    method: str,
    kwargs: dict[str, Any],
    properties: dict[str, Any],
    required: list[str],
) -> None:
    """Apply a validation step's information to the JSON Schema properties dict."""
    col_list = _step_columns(kwargs)
    if col_list is None:
        return

    for col in col_list:
        if col not in properties:
            properties[col] = {}

        if method == "col_vals_not_null":
            if col not in required:
                required.append(col)
        elif method == "col_vals_not_blank":
            # A string with a character that isn't whitespace (a `col_vals_regex()` pattern for the
            # column is kept, since there's only one); a null fails too unless `na_pass=True`
            properties[col].setdefault("pattern", "\\S")
            if not kwargs.get("na_pass") and col not in required:
                required.append(col)
        elif method in _BOUND_KEYWORDS and "value" in kwargs:
            _tighten_bound(properties[col], _BOUND_KEYWORDS[method], kwargs["value"])
        elif method == "col_vals_in_set" and "set" in kwargs:
            properties[col]["enum"] = kwargs["set"]
        elif method == "col_vals_regex" and "pattern" in kwargs:
            properties[col]["pattern"] = kwargs["pattern"]
        elif method == "col_vals_within_spec":
            spec = kwargs.get("spec", "")
            # Reverse map
            for json_fmt, pb_spec in _JSON_SCHEMA_FORMAT_MAP.items():
                if pb_spec == spec:
                    properties[col]["format"] = json_fmt
                    break
        elif method == "col_vals_between":
            # A bound that isn't inclusive is an exclusive one
            include_left, include_right = kwargs.get("inclusive", (True, True))
            if "left" in kwargs:
                keyword = "minimum" if include_left else "exclusiveMinimum"
                _tighten_bound(properties[col], keyword, kwargs["left"])
            if "right" in kwargs:
                keyword = "maximum" if include_right else "exclusiveMaximum"
                _tighten_bound(properties[col], keyword, kwargs["right"])
        elif method == "col_vals_eq" and "value" in kwargs:
            properties[col]["const"] = kwargs["value"]
        elif method == "col_vals_str_len":
            _set_lengths(properties[col], kwargs)


# The keyword for the bound of each comparison
_BOUND_KEYWORDS = {
    "col_vals_ge": "minimum",
    "col_vals_le": "maximum",
    "col_vals_gt": "exclusiveMinimum",
    "col_vals_lt": "exclusiveMaximum",
}
