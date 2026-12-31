from __future__ import annotations

import datetime
import json
import tempfile
from decimal import Decimal

import polars as pl
import pytest

import pointblank as pb
from pointblank.adapters import (
    ContractAdapter,
    ContractImport,
    MappedConstraint,
    export_contract,
    get_adapter,
    import_contract,
    list_adapters,
    register_adapter,
)
from pointblank.adapters._registry import _ADAPTER_REGISTRY


@pytest.fixture
def simple_df():
    """Simple DataFrame for testing."""
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", "Dave", "Eve"],
            "age": [25, 30, 35, 40, 45],
            "email": [
                "alice@example.com",
                "bob@example.com",
                "charlie@example.com",
                "dave@example.com",
                "eve@example.com",
            ],
            "status": ["active", "active", "inactive", "active", "inactive"],
        }
    )


@pytest.fixture
def json_schema_dict():
    """A JSON Schema document as a dict."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "User Profile",
        "description": "Schema for user profile data",
        "type": "object",
        "properties": {
            "age": {"type": "integer", "minimum": 0, "maximum": 150},
            "email": {"type": "string", "format": "email"},
            "status": {"type": "string", "enum": ["active", "inactive", "pending"]},
            "name": {"type": "string", "pattern": "^[A-Za-z ]+$"},
            "score": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 100},
        },
        "required": ["age", "email"],
    }


@pytest.fixture
def frictionless_schema_dict():
    """A Frictionless Table Schema as a dict."""
    return {
        "fields": [
            {
                "name": "id",
                "type": "integer",
                "constraints": {"required": True, "unique": True},
            },
            {
                "name": "name",
                "type": "string",
                "constraints": {"required": True},
            },
            {
                "name": "age",
                "type": "integer",
                "constraints": {"minimum": 0, "maximum": 150},
            },
            {
                "name": "status",
                "type": "string",
                "constraints": {"enum": ["active", "inactive"]},
            },
            {
                "name": "email",
                "type": "string",
                "constraints": {"pattern": r"^[^@]+@[^@]+\.[^@]+$"},
            },
        ],
        "primaryKey": "id",
    }


@pytest.fixture
def frictionless_datapackage_dict(frictionless_schema_dict):
    """A Frictionless Data Package with one resource."""
    return {
        "name": "my-package",
        "resources": [
            {
                "name": "users",
                "path": "users.csv",
                "schema": frictionless_schema_dict,
            },
            {
                "name": "orders",
                "path": "orders.csv",
                "schema": {
                    "fields": [
                        {"name": "order_id", "type": "integer"},
                        {"name": "user_id", "type": "integer"},
                    ]
                },
            },
        ],
    }


class TestRegistry:
    def test_builtin_adapters_registered(self):
        """Built-in adapters should be registered on import."""
        adapters = list_adapters()
        assert "json_schema" in adapters
        assert "frictionless" in adapters
        assert "dbt" in adapters
        assert "odcs" in adapters

    def test_get_adapter_json_schema(self):
        adapter = get_adapter("json_schema")
        assert adapter.format_name == "json_schema"
        assert adapter.supports_import is True
        assert adapter.supports_export is True

    def test_get_adapter_frictionless(self):
        adapter = get_adapter("frictionless")
        assert adapter.format_name == "frictionless"

    def test_get_adapter_unknown_raises(self):
        with pytest.raises(ValueError, match="No adapter registered"):
            get_adapter("nonexistent_format")

    def test_list_adapters_info(self):
        adapters = list_adapters()
        for name, info in adapters.items():
            assert "class" in info
            assert "file_extensions" in info
            assert "supports_import" in info
            assert "supports_export" in info

    def test_register_custom_adapter(self):
        """Custom adapters can be registered via decorator."""

        @register_adapter("test_custom")
        class TestCustomAdapter(ContractAdapter):
            format_name = "test_custom"
            file_extensions = [".custom"]

            @staticmethod
            def detect(source):
                return False

            def import_contract(self, source, **kwargs):
                return ContractImport(source_format="test_custom")

        assert "test_custom" in list_adapters()
        adapter = get_adapter("test_custom")
        assert adapter.format_name == "test_custom"

        # Cleanup
        del _ADAPTER_REGISTRY["test_custom"]


class TestContractImport:
    def test_to_validate(self, simple_df):
        result = ContractImport(
            source_format="test",
            columns=[("age", "Int64"), ("name", "String")],
            constraints=[
                MappedConstraint(
                    method="col_vals_ge",
                    kwargs={"columns": "age", "value": 0},
                ),
                MappedConstraint(
                    method="col_vals_not_null",
                    kwargs={"columns": "name"},
                ),
            ],
        )
        validation = result.to_validate(data=simple_df)
        # Should have schema check + 2 constraint steps
        assert len(validation.validation_info) == 3

    def test_to_contract(self):
        result = ContractImport(
            source_format="test",
            columns=[("age", "Int64")],
            constraints=[
                MappedConstraint(
                    method="col_vals_ge",
                    kwargs={"columns": "age", "value": 0},
                ),
            ],
            metadata={"description": "Test contract"},
        )
        contract = result.to_contract(name="my_contract")
        assert contract.name == "my_contract"
        assert contract.description == "Test contract"
        assert contract.schema is not None
        assert len(contract.steps) == 1
        assert contract.steps[0].method == "col_vals_ge"

    def test_to_python(self):
        result = ContractImport(
            source_format="test",
            columns=[("age", "Int64")],
            constraints=[
                MappedConstraint(method="col_vals_ge", kwargs={"columns": "age", "value": 0}),
            ],
        )
        code = result.to_python()
        assert "import pointblank as pb" in code
        assert "pb.Validate(data=data)" in code
        assert ".col_vals_ge(" in code
        assert "pb.Schema(" in code

    def test_to_yaml(self):
        result = ContractImport(
            source_format="test",
            columns=[("age", "Int64")],
            constraints=[
                MappedConstraint(method="col_vals_ge", kwargs={"columns": "age", "value": 0}),
            ],
        )
        yaml_str = result.to_yaml()
        assert "col_schema_match" in yaml_str
        assert "col_vals_ge" in yaml_str

    def test_summary(self):
        result = ContractImport(
            source_format="json_schema",
            source_path="/path/to/file.json",
            columns=[("a", "Int64"), ("b", "String")],
            constraints=[MappedConstraint(method="col_vals_ge", kwargs={})],
            warnings=["Some warning"],
            coverage=0.8,
        )
        summary = result.summary()
        assert "json_schema" in summary
        assert "Columns detected: 2" in summary
        assert "Constraints mapped: 1" in summary
        assert "80%" in summary
        assert "Some warning" in summary

    def test_repr(self):
        result = ContractImport(
            source_format="json_schema",
            columns=[("a", "Int64")],
            constraints=[MappedConstraint(method="col_vals_ge", kwargs={})],
            coverage=1.0,
        )
        assert "json_schema" in repr(result)
        assert "columns=1" in repr(result)


class TestJSONSchemaImport:
    def test_import_from_dict(self, json_schema_dict):
        result = import_contract(json_schema_dict, format="json_schema")

        assert result.source_format == "json_schema"
        assert len(result.columns) == 5
        assert result.metadata.get("title") == "User Profile"
        assert result.metadata.get("description") == "Schema for user profile data"

        # Check column dtypes
        col_map = dict(result.columns)
        assert col_map["age"] == "Int64"
        assert col_map["email"] == "String"
        assert col_map["status"] == "String"
        assert col_map["score"] == "Float64"

    def test_import_constraints_minimum_maximum(self, json_schema_dict):
        result = import_contract(json_schema_dict, format="json_schema")

        methods = [(c.method, c.kwargs) for c in result.constraints]

        # age has minimum=0, maximum=150
        assert ("col_vals_ge", {"columns": "age", "value": 0, "na_pass": True}) in methods
        assert ("col_vals_le", {"columns": "age", "value": 150, "na_pass": True}) in methods

    def test_import_constraints_exclusive(self, json_schema_dict):
        result = import_contract(json_schema_dict, format="json_schema")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        # score has exclusiveMinimum=0, exclusiveMaximum=100
        assert ("col_vals_gt", {"columns": "score", "value": 0, "na_pass": True}) in methods
        assert ("col_vals_lt", {"columns": "score", "value": 100, "na_pass": True}) in methods

    def test_import_constraints_enum(self, json_schema_dict):
        result = import_contract(json_schema_dict, format="json_schema")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        assert (
            "col_vals_in_set",
            {"columns": "status", "set": ["active", "inactive", "pending", None]},
        ) in methods

    def test_import_constraints_required(self, json_schema_dict):
        result = import_contract(json_schema_dict, format="json_schema")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        assert ("col_vals_not_null", {"columns": "age"}) in methods
        assert ("col_vals_not_null", {"columns": "email"}) in methods

    def test_import_required_property_without_a_schema(self):
        schema = {
            "type": "object",
            "properties": {"b": {"type": "string"}},
            "required": ["a", "b"],
        }
        result = import_contract(schema, format="json_schema")

        assert result.columns == [("b", "String"), ("a", None)]
        assert [(c.method, c.kwargs) for c in result.constraints] == [
            ("col_vals_not_null", {"columns": "b"}),
            ("col_vals_not_null", {"columns": "a"}),
        ]
        assert "a" not in schema["properties"]

    def test_import_array_of_objects(self, json_schema_dict):
        expected = import_contract(json_schema_dict, format="json_schema")
        version = json_schema_dict.pop("$schema")
        # It's detected with or without the `$schema`
        for schema in ({}, {"$schema": version}):
            result = import_contract({**schema, "type": "array", "items": json_schema_dict})

            assert result.source_format == "json_schema"
            assert result.source_version == schema.get("$schema")
            assert result.columns == expected.columns
            assert result.constraints == expected.constraints
            assert result.metadata == expected.metadata
            assert (result.warnings, result.coverage) == ([], 1.0)

    def test_import_array_of_objects_with_its_own_title(self):
        schema = {
            "title": "Users",
            "type": "array",
            "items": {"title": "User", "description": "A user", "properties": {"a": {}}},
        }
        result = import_contract(schema, format="json_schema")

        assert result.metadata == {"title": "Users", "description": "A user"}

    def test_import_unread_keywords_of_the_table_are_warnings(self):
        rows = {
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": False,
            "dependentRequired": {"a": ["b"]},
        }
        result = import_contract(
            {"type": "array", "items": rows, "minItems": 1}, format="json_schema"
        )

        assert result.warnings == [
            "JSON Schema keyword 'minItems' has no Pointblank equivalent — skipped.",
            "JSON Schema keyword 'dependentRequired' has no Pointblank equivalent — skipped.",
        ]
        assert result.coverage == pytest.approx(1 / 3)

        # The columns aren't found when they're in an `allOf`, but the import says so
        result = import_contract({"allOf": [rows]}, format="json_schema")
        assert result.columns == []
        assert result.warnings == [
            "JSON Schema keyword 'allOf' has no Pointblank equivalent — skipped."
        ]

        # The `items` aren't read when they're a list of schemas (one for each position)
        result = import_contract({"type": "array", "items": [rows]}, format="json_schema")
        assert result.columns == []
        assert result.warnings == [
            "JSON Schema keyword 'items' has no Pointblank equivalent — skipped."
        ]

    def test_import_required_given_as_one_name(self):
        schema = {"type": "object", "properties": {"id": {"type": "integer"}}, "required": "id"}
        result = import_contract(schema, format="json_schema")

        assert result.columns == [("id", "Int64")]
        assert [(c.method, c.kwargs) for c in result.constraints] == [
            ("col_vals_not_null", {"columns": "id"})
        ]

    def test_import_constraints_pattern(self, json_schema_dict):
        result = import_contract(json_schema_dict, format="json_schema")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        assert (
            "col_vals_regex",
            {"columns": "name", "pattern": "^[A-Za-z ]+$", "na_pass": True},
        ) in methods

    def test_import_constraints_format_email(self, json_schema_dict):
        result = import_contract(json_schema_dict, format="json_schema")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        assert (
            "col_vals_within_spec",
            {"columns": "email", "spec": "email", "na_pass": True},
        ) in methods

    @pytest.mark.parametrize(
        "format_name, spec", [("uri", "url"), ("ipv4", "ipv4"), ("ipv6", "ipv6")]
    )
    def test_import_constraints_format(self, format_name, spec):
        schema = {"properties": {"x": {"type": "string", "format": format_name}}}
        result = import_contract(schema, format="json_schema")

        assert [(c.method, c.kwargs) for c in result.constraints] == [
            ("col_vals_within_spec", {"columns": "x", "spec": spec, "na_pass": True})
        ]
        assert result.warnings == []

    def test_import_constraints_format_uri_reference(self):
        # A relative reference (such as `/images/logo.png`) is valid here, but it isn't a URL
        schema = {"properties": {"image": {"type": "string", "format": "uri-reference"}}}
        result = import_contract(schema, format="json_schema")

        assert result.constraints == []
        assert result.warnings == [
            "Column 'image': JSON Schema format 'uri-reference' has no "
            "Pointblank equivalent — skipped."
        ]

    def test_import_from_file(self, json_schema_dict):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".schema.json", delete=False) as f:
            json.dump(json_schema_dict, f)
            f.flush()
            result = import_contract(f.name, format="json_schema")

        assert result.source_format == "json_schema"
        assert result.source_path == f.name
        assert len(result.columns) == 5

    def test_import_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            import_contract("/nonexistent/file.schema.json", format="json_schema")

    def test_import_invalid_type(self):
        with pytest.raises(TypeError, match="must be a file path"):
            import_contract(12345, format="json_schema")

    def test_to_validate_end_to_end(self, json_schema_dict, simple_df):
        result = import_contract(json_schema_dict, format="json_schema")
        validation = result.to_validate(data=simple_df)
        validation.interrogate()
        # Should complete without error

    def test_auto_detect_json_schema(self, json_schema_dict):
        """Auto-detection works for JSON Schema dicts."""
        result = import_contract(json_schema_dict)  # no format specified
        assert result.source_format == "json_schema"

    def test_const_constraint(self):
        schema = {
            "type": "object",
            "properties": {
                "version": {"type": "string", "const": "v2"},
            },
        }
        result = import_contract(schema, format="json_schema")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert ("col_vals_eq", {"columns": "version", "value": "v2", "na_pass": True}) in methods

    def test_nullable_union_type(self):
        schema = {
            "type": "object",
            "properties": {
                "nickname": {"type": ["string", "null"]},
            },
        }
        result = import_contract(schema, format="json_schema")
        col_map = dict(result.columns)
        assert col_map["nickname"] == "String"


class TestJSONSchemaExport:
    def test_export_from_contract(self):
        contract = pb.Contract(
            name="test_export",
            schema=pb.Schema(age="Int64", name="String"),
            steps=[
                pb.Step("col_vals_ge", columns="age", value=0),
                pb.Step("col_vals_not_null", columns="name"),
            ],
        )
        result = export_contract(contract, format="json_schema")

        assert result["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert result["title"] == "test_export"
        assert "properties" in result
        assert result["properties"]["age"]["type"] == "integer"
        assert result["properties"]["age"]["minimum"] == 0
        assert "name" in result["required"]

    def test_export_to_file(self):
        contract = pb.Contract(
            name="test_file_export",
            schema=pb.Schema(id="Int64"),
            steps=[],
        )
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            export_contract(contract, f.name, format="json_schema")
            f.flush()

        with open(f.name) as fh:
            data = json.load(fh)

        assert data["title"] == "test_file_export"
        assert "properties" in data

    def test_export_invalid_type_raises(self):
        with pytest.raises(TypeError, match="Expected a Validate or Contract"):
            export_contract("not a contract", format="json_schema")


class TestFrictionlessImport:
    def test_import_from_dict(self, frictionless_schema_dict):
        result = import_contract(frictionless_schema_dict, format="frictionless")

        assert result.source_format == "frictionless"
        assert len(result.columns) == 5

        col_map = dict(result.columns)
        assert col_map["id"] == "Int64"
        assert col_map["name"] == "String"
        assert col_map["age"] == "Int64"
        assert col_map["status"] == "String"

    def test_import_constraints_required(self, frictionless_schema_dict):
        result = import_contract(frictionless_schema_dict, format="frictionless")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        assert ("col_vals_not_null", {"columns": "id"}) in methods
        assert ("col_vals_not_null", {"columns": "name"}) in methods

    def test_import_constraints_unique(self, frictionless_schema_dict):
        result = import_contract(frictionless_schema_dict, format="frictionless")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        assert ("rows_distinct", {"columns_subset": "id"}) in methods

    def test_import_constraints_min_max(self, frictionless_schema_dict):
        result = import_contract(frictionless_schema_dict, format="frictionless")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        assert ("col_vals_ge", {"columns": "age", "value": 0, "na_pass": True}) in methods
        assert ("col_vals_le", {"columns": "age", "value": 150, "na_pass": True}) in methods

    def test_import_constraints_enum(self, frictionless_schema_dict):
        result = import_contract(frictionless_schema_dict, format="frictionless")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        assert (
            "col_vals_in_set",
            {"columns": "status", "set": ["active", "inactive", None]},
        ) in methods

    def test_import_constraints_pattern(self, frictionless_schema_dict):
        result = import_contract(frictionless_schema_dict, format="frictionless")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        assert (
            "col_vals_regex",
            {"columns": "email", "pattern": r"^[^@]+@[^@]+\.[^@]+$", "na_pass": True},
        ) in methods

    def test_import_primary_key(self, frictionless_schema_dict):
        """Primary key should generate not_null + distinct constraints."""
        result = import_contract(frictionless_schema_dict, format="frictionless")
        methods = [(c.method, c.kwargs) for c in result.constraints]

        # Primary key "id" should have not_null
        not_null_cols = [
            c.kwargs["columns"] for c in result.constraints if c.method == "col_vals_not_null"
        ]
        assert "id" in not_null_cols

    def test_import_from_datapackage(self, frictionless_datapackage_dict):
        """Import from a Data Package selects the first resource by default."""
        result = import_contract(frictionless_datapackage_dict, format="frictionless")
        assert len(result.columns) == 5  # users table

    def test_import_from_datapackage_by_name(self, frictionless_datapackage_dict):
        """Import a specific resource by name."""
        result = import_contract(
            frictionless_datapackage_dict, format="frictionless", resource="orders"
        )
        assert len(result.columns) == 2
        col_names = [name for name, _ in result.columns]
        assert "order_id" in col_names

    def test_import_from_datapackage_by_index(self, frictionless_datapackage_dict):
        result = import_contract(frictionless_datapackage_dict, format="frictionless", resource=1)
        assert len(result.columns) == 2

    def test_import_from_datapackage_invalid_name(self, frictionless_datapackage_dict):
        with pytest.raises(ValueError, match="not found"):
            import_contract(
                frictionless_datapackage_dict, format="frictionless", resource="nonexistent"
            )

    def test_import_from_file(self, frictionless_schema_dict):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(frictionless_schema_dict, f)
            f.flush()
            result = import_contract(f.name, format="frictionless")

        assert result.source_format == "frictionless"
        assert result.source_path == f.name

    def test_import_foreign_key_warning(self):
        """Foreign keys should produce a warning since cross-table is unsupported."""
        schema = {
            "fields": [
                {"name": "user_id", "type": "integer"},
            ],
            "foreignKeys": [
                {
                    "fields": ["user_id"],
                    "reference": {"resource": "users", "fields": ["id"]},
                }
            ],
        }
        result = import_contract(schema, format="frictionless")
        assert len(result.warnings) == 1
        assert "Foreign key" in result.warnings[0]
        assert result.coverage < 1.0

    def test_to_validate_end_to_end(self, frictionless_schema_dict, simple_df):
        result = import_contract(frictionless_schema_dict, format="frictionless")
        validation = result.to_validate(data=simple_df)
        validation.interrogate()

    def test_auto_detect_frictionless(self, frictionless_schema_dict):
        """Auto-detection works for Frictionless dicts."""
        result = import_contract(frictionless_schema_dict)
        assert result.source_format == "frictionless"


class TestFrictionlessPattern:
    """A field's pattern has to match the whole value, and `col_vals_regex()` finds it anywhere."""

    values = ["ABC", "ABCDEF", "xABC", "abc", "US$", None]

    @pytest.mark.parametrize(
        "pattern, valid",
        [
            ("[A-Z]{3}", ["ABC"]),
            ("ABC|abc", ["ABC", "abc"]),
            ("^ABC", ["ABC"]),
            ("^ABC$", ["ABC"]),
            (r"^US\$", ["US$"]),
            ("(?i)abc", ["ABC", "abc"]),
        ],
    )
    def test_import(self, pattern, valid, tmp_path):
        import polars as pl

        fields = [{"name": "a", "type": "string", "constraints": {"pattern": pattern}}]
        data = pl.DataFrame({"a": self.values})

        step = import_contract({"fields": fields}, format="frictionless").constraints[0]
        validation = pb.Validate(data).col_vals_regex(**step.kwargs).interrogate()
        assert validation.get_sundered_data()["a"].to_list() == [*valid, None]

        path = tmp_path / "tableschema.json"
        path.write_text(json.dumps({"fields": fields}))
        metadata = pb.import_metadata(path, format="frictionless")
        validation = metadata.to_validate(data.drop_nulls()).interrogate()
        n_passed = [
            s.n_passed for s in validation.validation_info if s.assertion_type == "col_vals_regex"
        ]
        assert n_passed == [len(valid)]

    @pytest.mark.parametrize(
        "pattern", ["ABC", "^ABC", "C$", "^A|C$", "(?i)abc", r"^US\$", "^ABC$"]
    )
    def test_export_keeps_the_values_that_match(self, pattern):
        import re

        step = pb.Step("col_vals_regex", columns="a", pattern=pattern)
        contract = pb.Contract(name="c", steps=[step])
        exported = export_contract(contract, format="frictionless")
        whole = exported["fields"][0]["constraints"]["pattern"]
        imported = import_contract(exported, format="frictionless").constraints[0]

        for value in filter(None, self.values):
            found = re.search(pattern, value) is not None
            assert (re.match(f"^{whole}$", value) is not None) is found
            assert (re.search(imported.kwargs["pattern"], value) is not None) is found


class TestFrictionlessResource:
    """A Data Resource, and schemas that are in files of their own."""

    @pytest.fixture
    def resource(self):
        # As written by `frictionless describe users.csv --json`
        return {
            "name": "users",
            "type": "table",
            "path": "users.csv",
            "scheme": "file",
            "format": "csv",
            "mediatype": "text/csv",
            "encoding": "utf-8",
            "schema": {"fields": [{"name": "id", "type": "integer"}]},
        }

    def test_resource_from_dict(self, resource):
        result = import_contract(resource)

        assert result.source_format == "frictionless"
        assert result.columns == [("id", "Int64")]

    def test_document_with_another_kind_of_schema(self):
        # In an ODCS document, `schema` is a list of tables
        table = {"name": "users", "properties": [{"name": "id", "logicalType": "integer"}]}
        document = {"kind": "DataContract", "apiVersion": "v3.0.2", "schema": [table]}

        assert import_contract(document).source_format == "odcs"

    @pytest.mark.parametrize("name", ["users.resource.json", "users.json"])
    def test_resource_from_file(self, tmp_path, resource, name):
        path = tmp_path / name
        path.write_text(json.dumps(resource), encoding="utf-8")

        result = import_contract(str(path))

        assert result.source_format == "frictionless"
        assert result.columns == [("id", "Int64")]

    def test_schema_in_a_file(self, tmp_path, resource, frictionless_schema_dict):
        (tmp_path / "schemas").mkdir()
        schema_path = tmp_path / "schemas" / "users.json"
        schema_path.write_text(json.dumps(frictionless_schema_dict), encoding="utf-8")
        resource["schema"] = "schemas/users.json"
        expected = import_contract(frictionless_schema_dict)

        documents = {"a.resource.json": resource, "a.datapackage.json": {"resources": [resource]}}
        for name, document in documents.items():
            path = tmp_path / name
            path.write_text(json.dumps(document), encoding="utf-8")
            result = import_contract(str(path))

            assert result.columns == expected.columns
            assert result.constraints == expected.constraints

    def test_schema_in_a_file_that_is_not_there(self, tmp_path, resource):
        path = tmp_path / "users.resource.json"
        path.write_text(json.dumps({**resource, "schema": "users.json"}), encoding="utf-8")

        with pytest.raises(FileNotFoundError, match="schema was not found: .*users.json"):
            import_contract(str(path))

    @pytest.mark.parametrize("schema", ["../users.json", "/etc/users.json"])
    def test_schema_outside_of_the_folder(self, resource, schema):
        # The Data Package standard doesn't allow absolute paths or paths to a parent folder
        with pytest.raises(ValueError, match="must be relative and within its folder"):
            import_contract({**resource, "schema": schema}, format="frictionless")

    def test_schema_given_as_a_url(self, resource):
        with pytest.raises(ValueError, match="is a URL .*, which isn't downloaded"):
            import_contract({**resource, "schema": "https://example.com/users.json"})

    def test_resource_with_a_schema_file_from_dict(self, tmp_path, monkeypatch, resource):
        # The `$schema` of a Data Resource (v2) isn't taken for a JSON Schema
        (tmp_path / "users.json").write_text(json.dumps(resource["schema"]), encoding="utf-8")
        resource["$schema"] = "https://datapackage.org/profiles/2.0/dataresource.json"
        resource["schema"] = "users.json"
        monkeypatch.chdir(tmp_path)

        result = import_contract(resource)

        assert result.source_format == "frictionless"
        assert result.columns == [("id", "Int64")]


class TestFrictionlessExport:
    def test_export_from_contract(self):
        contract = pb.Contract(
            name="test_export",
            schema=pb.Schema(id="Int64", name="String", age="Int64"),
            steps=[
                pb.Step("col_vals_not_null", columns="id"),
                pb.Step("rows_distinct", columns="id"),
                pb.Step("col_vals_ge", columns="age", value=0),
            ],
        )
        result = export_contract(contract, format="frictionless")

        assert "fields" in result
        fields = result["fields"]
        assert len(fields) == 3

        # Check field types
        field_map = {f["name"]: f for f in fields}
        assert field_map["id"]["type"] == "integer"
        assert field_map["name"]["type"] == "string"
        assert field_map["id"]["constraints"]["required"] is True
        assert field_map["id"]["constraints"]["unique"] is True
        assert field_map["age"]["constraints"]["minimum"] == 0

    def test_export_to_file(self):
        contract = pb.Contract(
            name="test",
            schema=pb.Schema(x="Int64"),
            steps=[],
        )
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            export_contract(contract, f.name, format="frictionless")

        with open(f.name) as fh:
            data = json.load(fh)
        assert "fields" in data


class TestFrictionlessV2:
    """The rules of a Table Schema that aren't in the `constraints` of its fields."""

    @staticmethod
    def _import(*fields, **table_schema):
        result = import_contract({"fields": list(fields), **table_schema}, format="frictionless")
        return result, [(c.method, c.kwargs) for c in result.constraints]

    def test_unique_keys(self):
        result, rules = self._import(
            {"name": "a", "constraints": {"unique": True}},
            {"name": "b"},
            uniqueKeys=[["a"], ["a", "b"]],
        )

        # The one for `a` is also a constraint of its field
        assert rules == [
            ("rows_distinct", {"columns_subset": "a"}),
            ("rows_distinct", {"columns_subset": ["a", "b"]}),
        ]
        assert (result.warnings, result.coverage) == ([], 1.0)

        tbl = pl.DataFrame({"a": [1, 1, 2], "b": [1, 1, 1]})
        validation = result.to_validate(tbl).interrogate()
        assert validation.n_failed() == {1: 2, 2: 2}

    @pytest.mark.parametrize(
        "categories", [[0, 1], [{"value": 0, "label": "no"}, {"value": 1, "label": "yes"}]]
    )
    def test_categories(self, categories):
        result, rules = self._import({"name": "a", "type": "integer", "categories": categories})

        assert rules == [("col_vals_in_set", {"columns": "a", "set": [0, 1, None]})]
        assert (result.warnings, result.coverage) == ([], 1.0)

    @pytest.mark.parametrize("field_format, spec", [("email", "email"), ("uri", "url")])
    def test_string_format(self, field_format, spec):
        result, rules = self._import({"name": "a", "type": "string", "format": field_format})

        assert rules == [("col_vals_within_spec", {"columns": "a", "spec": spec, "na_pass": True})]
        assert (result.warnings, result.coverage) == ([], 1.0)

    def test_formats_without_a_check(self):
        result, rules = self._import(
            {"name": "a", "type": "string", "format": "uuid"},
            {"name": "b", "type": "string", "format": "default"},
            {"name": "c", "type": "date", "format": "%d/%m/%Y"},
        )

        assert rules == []
        assert result.warnings == [
            "Column 'a': Frictionless format 'uuid' has no Pointblank equivalent — skipped."
        ]
        assert result.coverage == 0.0

    def test_coverage(self):
        result, rules = self._import(
            {"name": "a", "categories": ["x", "y"], "constraints": {"jsonSchema": {}}},
            uniqueKeys=[["a"]],
        )

        assert [method for method, _ in rules] == ["col_vals_in_set", "rows_distinct"]
        assert result.coverage == pytest.approx(2 / 3)


class TestImportContractAPI:
    def test_format_required_or_detectable(self):
        """Should raise if format can't be detected."""
        with pytest.raises(ValueError, match="Could not auto-detect"):
            import_contract({"random": "data"})

    def test_unsupported_format_raises(self):
        with pytest.raises(ValueError, match="No adapter registered"):
            import_contract("file.txt", format="made_up_format")


class TestExportContractAPI:
    def test_unsupported_format_raises(self):
        with pytest.raises(ValueError, match="No adapter registered"):
            export_contract(pb.Contract(name="x"), format="made_up_format")

    def test_export_from_validate_keeps_the_table_name(self, simple_df):
        validation = pb.Validate(data=simple_df, tbl_name="users", version="2.1.0")
        validation = validation.col_vals_not_null(columns="id")

        assert export_contract(validation, format="json_schema")["title"] == "users"
        assert validation.to_json_schema()["title"] == "users"
        assert export_contract(validation, format="dbt")["models"][0]["name"] == "users"

        odcs = export_contract(validation, format="odcs")
        assert (odcs["id"], odcs["name"], odcs["version"]) == ("users", "users", "2.1.0")
        assert odcs["schema"][0]["name"] == "users"

    def test_export_from_validate_without_a_table_name(self, simple_df):
        validation = pb.Validate(data=simple_df).col_vals_not_null(columns="id")

        assert "title" not in export_contract(validation, format="json_schema")

        odcs = export_contract(validation, format="odcs")
        assert (odcs["id"], odcs["name"], odcs["version"]) == ("validation", "validation", "1.0.0")


class TestRoundTrip:
    def test_json_schema_roundtrip(self):
        """Import JSON Schema -> export -> re-import should produce equivalent constraints."""
        original_schema = {
            "type": "object",
            "properties": {
                "age": {"type": "integer", "minimum": 0, "maximum": 150},
                "status": {"type": "string", "enum": ["active", "inactive"]},
            },
            "required": ["age"],
        }

        # Import
        imported = import_contract(original_schema, format="json_schema")

        # Create a contract from it
        contract = imported.to_contract(name="roundtrip_test")

        # Export back to JSON Schema
        exported = export_contract(contract, format="json_schema")

        # Re-import
        reimported = import_contract(exported, format="json_schema")

        # Verify same constraints exist (use frozenset for list values)
        def _hashable_kwargs(kwargs):
            items = []
            for k, v in sorted(kwargs.items()):
                items.append((k, tuple(v) if isinstance(v, list) else v))
            return tuple(items)

        original_methods = {(c.method, _hashable_kwargs(c.kwargs)) for c in imported.constraints}
        roundtrip_methods = {(c.method, _hashable_kwargs(c.kwargs)) for c in reimported.constraints}
        assert original_methods == roundtrip_methods

    def test_frictionless_roundtrip(self):
        """Import Frictionless -> export -> re-import should produce equivalent constraints."""
        original_schema = {
            "fields": [
                {
                    "name": "age",
                    "type": "integer",
                    "constraints": {"required": True, "minimum": 0},
                },
                {
                    "name": "status",
                    "type": "string",
                    "constraints": {"enum": ["active", "inactive"]},
                },
            ],
        }

        imported = import_contract(original_schema, format="frictionless")
        contract = imported.to_contract(name="roundtrip_test")
        exported = export_contract(contract, format="frictionless")
        reimported = import_contract(exported, format="frictionless")

        def _hashable_kwargs(kwargs):
            items = []
            for k, v in sorted(kwargs.items()):
                items.append((k, tuple(v) if isinstance(v, list) else v))
            return tuple(items)

        original_methods = {(c.method, _hashable_kwargs(c.kwargs)) for c in imported.constraints}
        roundtrip_methods = {(c.method, _hashable_kwargs(c.kwargs)) for c in reimported.constraints}
        assert original_methods == roundtrip_methods


# ── dbt adapter fixtures ─────────────────────────────────────────────────────


@pytest.fixture
def dbt_schema_dict():
    """A dbt schema.yml document as a dict."""
    return {
        "version": 2,
        "models": [
            {
                "name": "users",
                "description": "User accounts table",
                "columns": [
                    {
                        "name": "id",
                        "data_type": "integer",
                        "data_tests": ["not_null", "unique"],
                    },
                    {
                        "name": "name",
                        "data_type": "varchar",
                        "data_tests": ["not_null"],
                    },
                    {
                        "name": "age",
                        "data_type": "integer",
                    },
                    {
                        "name": "status",
                        "data_type": "string",
                        "data_tests": [
                            {"accepted_values": {"values": ["active", "inactive", "pending"]}}
                        ],
                    },
                    {
                        "name": "email",
                        "data_type": "varchar(256)",
                    },
                ],
            }
        ],
    }


@pytest.fixture
def dbt_schema_legacy_tests():
    """A dbt schema.yml using the legacy 'tests' key."""
    return {
        "version": 2,
        "models": [
            {
                "name": "orders",
                "columns": [
                    {
                        "name": "order_id",
                        "data_type": "integer",
                        "tests": ["not_null", "unique"],
                    },
                    {
                        "name": "user_id",
                        "data_type": "integer",
                        "tests": [
                            {"relationships": {"to": "ref('users')", "field": "id"}},
                        ],
                    },
                ],
            }
        ],
    }


@pytest.fixture
def dbt_sources_dict():
    """A dbt schema.yml with sources instead of models."""
    return {
        "version": 2,
        "sources": [
            {
                "name": "raw",
                "tables": [
                    {
                        "name": "events",
                        "columns": [
                            {
                                "name": "event_id",
                                "data_type": "bigint",
                                "data_tests": ["not_null", "unique"],
                            },
                            {
                                "name": "event_type",
                                "data_type": "string",
                                "data_tests": [
                                    {"accepted_values": {"values": ["click", "view", "purchase"]}}
                                ],
                            },
                        ],
                    }
                ],
            }
        ],
    }


class TestDbtImport:
    def test_import_from_dict(self, dbt_schema_dict):
        result = import_contract(dbt_schema_dict, format="dbt")

        assert result.source_format == "dbt"
        assert len(result.columns) == 5
        assert result.metadata.get("title") == "users"
        assert result.metadata.get("description") == "User accounts table"

    def test_import_column_types(self, dbt_schema_dict):
        result = import_contract(dbt_schema_dict, format="dbt")
        col_map = dict(result.columns)
        assert col_map["id"] == "Int64"
        assert col_map["name"] == "String"
        assert col_map["age"] == "Int64"
        assert col_map["status"] == "String"
        assert col_map["email"] == "String"  # varchar(256) -> String

    def test_import_not_null(self, dbt_schema_dict):
        result = import_contract(dbt_schema_dict, format="dbt")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert ("col_vals_not_null", {"columns": "id"}) in methods
        assert ("col_vals_not_null", {"columns": "name"}) in methods

    def test_import_unique(self, dbt_schema_dict):
        result = import_contract(dbt_schema_dict, format="dbt")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert ("rows_distinct", {"columns_subset": "id"}) in methods

    def test_import_accepted_values(self, dbt_schema_dict):
        result = import_contract(dbt_schema_dict, format="dbt")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert (
            "col_vals_in_set",
            {"columns": "status", "set": ["active", "inactive", "pending", None]},
        ) in methods

    def test_import_legacy_tests_key(self, dbt_schema_legacy_tests):
        result = import_contract(dbt_schema_legacy_tests, format="dbt")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert ("col_vals_not_null", {"columns": "order_id"}) in methods
        assert ("rows_distinct", {"columns_subset": "order_id"}) in methods

    def test_import_relationship_warning(self, dbt_schema_legacy_tests):
        result = import_contract(dbt_schema_legacy_tests, format="dbt")
        assert any(
            "relationship" in w.lower() or "cross-table" in w.lower() for w in result.warnings
        )
        assert result.coverage < 1.0

    def test_import_from_sources(self, dbt_sources_dict):
        result = import_contract(dbt_sources_dict, format="dbt")
        assert result.source_format == "dbt"
        assert len(result.columns) == 2
        col_map = dict(result.columns)
        assert col_map["event_id"] == "Int64"

    def test_import_specific_model(self):
        doc = {
            "version": 2,
            "models": [
                {"name": "first", "columns": [{"name": "a"}]},
                {"name": "second", "columns": [{"name": "b"}, {"name": "c"}]},
            ],
        }
        result = import_contract(doc, format="dbt", model="second")
        assert len(result.columns) == 2
        col_names = [name for name, _ in result.columns]
        assert "b" in col_names

    def test_import_model_not_found(self, dbt_schema_dict):
        with pytest.raises(ValueError, match="not found"):
            import_contract(dbt_schema_dict, format="dbt", model="nonexistent")

    def test_import_from_file(self, dbt_schema_dict):
        import yaml as _yaml

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            _yaml.dump(dbt_schema_dict, f)
            f.flush()
            result = import_contract(f.name, format="dbt")

        assert result.source_format == "dbt"
        assert result.source_path == f.name

    def test_import_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            import_contract("/nonexistent/schema.yml", format="dbt")

    def test_import_invalid_type(self):
        with pytest.raises(TypeError, match="must be a file path"):
            import_contract(12345, format="dbt")

    def test_auto_detect_dbt(self, dbt_schema_dict):
        result = import_contract(dbt_schema_dict)
        assert result.source_format == "dbt"

    def test_to_validate_end_to_end(self, dbt_schema_dict, simple_df):
        result = import_contract(dbt_schema_dict, format="dbt")
        validation = result.to_validate(data=simple_df)
        validation.interrogate()

    def test_no_models_or_sources_raises(self):
        with pytest.raises(ValueError, match="No models or source tables"):
            import_contract({"version": 2}, format="dbt")


class TestDbtTestForms:
    """The ways of writing a test in a `schema.yml` file."""

    @staticmethod
    def _import(column_tests, model_tests=()):
        columns = [{"name": "a", "data_tests": column_tests}]
        model = {"name": "m", "columns": columns, "data_tests": list(model_tests)}
        result = import_contract({"version": 2, "models": [model]}, format="dbt")
        return result, [(c.method, c.kwargs) for c in result.constraints]

    def test_name_in_its_own_key(self):
        result, rules = self._import(
            [
                {"name": "a_is_there", "test_name": "not_null"},
                {"test_name": "accepted_values", "name": "a_is_known", "values": ["x", "y"]},
                {"test_name": "unique", "config": {"severity": "error"}},
            ],
            [
                {
                    "name": "a_and_b",
                    "test_name": "dbt_utils.unique_combination_of_columns",
                    "arguments": {"combination_of_columns": ["a", "b"]},
                }
            ],
        )

        assert rules == [
            ("col_vals_not_null", {"columns": "a"}),
            ("col_vals_in_set", {"columns": "a", "set": ["x", "y", None]}),
            ("rows_distinct", {"columns_subset": "a"}),
            ("rows_distinct", {"columns_subset": ["a", "b"]}),
        ]
        assert (result.warnings, result.coverage) == ([], 1.0)

    def test_name_in_its_own_key_without_an_equivalent(self):
        result, rules = self._import(
            [
                {"name": "a_is_small", "test_name": "dbt_utils.at_most_one"},
                {"name": "some", "test_name": "not_null", "config": {"where": "b > 0"}},
            ],
            [{"name": "same_size", "test_name": "dbt_utils.equal_rowcount"}],
        )

        assert rules == []
        assert result.warnings == [
            "Column 'a': dbt test 'dbt_utils.at_most_one' has no Pointblank equivalent — skipped.",
            "Column 'a': dbt test 'not_null' has a `where` condition ('b > 0'), so it checks only "
            "some rows — skipped.",
            "Model-level test 'dbt_utils.equal_rowcount' has no Pointblank equivalent — skipped.",
        ]

    def test_disabled_tests_are_left_out(self):
        result, rules = self._import(
            [
                {"not_null": {"config": {"enabled": False}}},
                {"unique": {"enabled": False}},
                {"test_name": "relationships", "config": {"enabled": False}},
                {"accepted_values": {"values": ["x"], "config": {"enabled": True}}},
            ],
            [{"dbt_utils.equal_rowcount": {"config": {"enabled": False}}}],
        )

        assert rules == [("col_vals_in_set", {"columns": "a", "set": ["x", None]})]
        assert (result.warnings, result.coverage) == ([], 1.0)


class TestDbtExport:
    def test_export_from_contract(self):
        contract = pb.Contract(
            name="test_model",
            description="A test model",
            schema=pb.Schema(id="Int64", name="String", age="Int64"),
            steps=[
                pb.Step("col_vals_not_null", columns="id"),
                pb.Step("rows_distinct", columns="id"),
                pb.Step("col_vals_in_set", columns="name", set=["Alice", "Bob"]),
            ],
        )
        result = export_contract(contract, format="dbt")

        assert result["version"] == 2
        assert len(result["models"]) == 1
        model = result["models"][0]
        assert model["name"] == "test_model"
        assert model["description"] == "A test model"

        col_map = {c["name"]: c for c in model["columns"]}
        assert "not_null" in col_map["id"]["data_tests"]
        assert "unique" in col_map["id"]["data_tests"]
        assert col_map["id"]["data_type"] == "integer"

    def test_export_to_file(self):
        import yaml as _yaml

        contract = pb.Contract(
            name="file_test",
            schema=pb.Schema(x="Int64"),
            steps=[],
        )
        with tempfile.NamedTemporaryFile(suffix=".yml", delete=False) as f:
            export_contract(contract, f.name, format="dbt")

        with open(f.name) as fh:
            data = _yaml.safe_load(fh)
        assert data["version"] == 2
        assert data["models"][0]["name"] == "file_test"

    def test_export_invalid_type_raises(self):
        with pytest.raises(TypeError, match="Expected a Validate or Contract"):
            export_contract("not a contract", format="dbt")


class TestDbtRoundTrip:
    def test_dbt_roundtrip(self):
        original = {
            "version": 2,
            "models": [
                {
                    "name": "users",
                    "columns": [
                        {
                            "name": "id",
                            "data_type": "integer",
                            "data_tests": ["not_null", "unique"],
                        },
                        {
                            "name": "status",
                            "data_type": "string",
                            "data_tests": [{"accepted_values": {"values": ["a", "b"]}}],
                        },
                    ],
                }
            ],
        }
        imported = import_contract(original, format="dbt")
        contract = imported.to_contract(name="roundtrip")
        exported = export_contract(contract, format="dbt")
        reimported = import_contract(exported, format="dbt")

        def _hashable_kwargs(kwargs):
            items = []
            for k, v in sorted(kwargs.items()):
                items.append((k, tuple(v) if isinstance(v, list) else v))
            return tuple(items)

        original_methods = {(c.method, _hashable_kwargs(c.kwargs)) for c in imported.constraints}
        roundtrip_methods = {(c.method, _hashable_kwargs(c.kwargs)) for c in reimported.constraints}
        assert original_methods == roundtrip_methods


class TestDbtConstraints:
    """The `constraints:` of a dbt model contract."""

    @staticmethod
    def _import(columns, constraints=None):
        model = {"name": "m", "config": {"contract": {"enforced": True}}, "columns": columns}
        if constraints is not None:
            model["constraints"] = constraints
        return import_contract({"version": 2, "models": [model]}, format="dbt")

    def test_column_constraints(self):
        result = self._import(
            [
                {"name": "id", "data_type": "int", "constraints": [{"type": "primary_key"}]},
                {"name": "a", "constraints": [{"type": "not_null"}, {"type": "unique"}]},
                {"name": "b", "constraints": None},
            ]
        )

        assert [(c.method, c.kwargs) for c in result.constraints] == [
            ("col_vals_not_null", {"columns": "id"}),
            ("rows_distinct", {"columns_subset": "id"}),
            ("col_vals_not_null", {"columns": "a"}),
            ("rows_distinct", {"columns_subset": "a"}),
        ]
        assert (result.warnings, result.coverage) == ([], 1.0)

    def test_model_constraints(self):
        result = self._import(
            [{"name": "a"}, {"name": "b"}],
            [{"type": "primary_key", "columns": ["a", "b"]}, {"type": "unique", "columns": ["b"]}],
        )

        assert [(c.method, c.kwargs) for c in result.constraints] == [
            ("col_vals_not_null", {"columns": "a"}),
            ("col_vals_not_null", {"columns": "b"}),
            ("rows_distinct", {"columns_subset": ["a", "b"]}),
            ("rows_distinct", {"columns_subset": "b"}),
        ]
        assert (result.warnings, result.coverage) == ([], 1.0)

    def test_constraint_that_is_also_a_test(self):
        result = self._import(
            [{"name": "id", "data_tests": ["not_null"], "constraints": [{"type": "not_null"}]}]
        )

        assert [c.method for c in result.constraints] == ["col_vals_not_null"]

    def test_constraints_without_an_equivalent(self):
        result = self._import(
            [
                {
                    "name": "a",
                    "constraints": [{"type": "not_null"}, {"type": "check", "expression": "a > 0"}],
                }
            ],
            [
                {"type": "foreign_key", "columns": ["a"], "to": "ref('x')", "to_columns": ["a"]},
                # Without its columns
                {"type": "unique"},
            ],
        )

        assert [c.method for c in result.constraints] == ["col_vals_not_null"]
        assert result.warnings == [
            "Column 'a': dbt constraint 'check' has no Pointblank equivalent — skipped.",
            "Model-level constraint 'foreign_key' has no Pointblank equivalent — skipped.",
            "Model-level constraint 'unique' has no Pointblank equivalent — skipped.",
        ]
        assert result.coverage == 0.25

    def test_constraints_are_checked(self):
        result = self._import([{"name": "id", "constraints": [{"type": "primary_key"}]}])
        validation = result.to_validate(pl.DataFrame({"id": [1, 1, 2, None]})).interrogate()

        assert [s.n_failed for s in validation.validation_info] == [1, 2]


class TestDbtNotEmptyString:
    @staticmethod
    def _schema(*tests):
        return {
            "version": 2,
            "models": [{"name": "m", "columns": [{"name": "s", "data_tests": list(tests)}]}],
        }

    def test_import(self):
        result = import_contract(
            self._schema(
                "dbt_utils.not_empty_string",
                {"dbt_utils.not_empty_string": None},
                {"dbt_utils.not_empty_string": {"trim_whitespace": True}},
                {"dbt_utils.not_empty_string": {"trim_whitespace": False}},
                {"dbt_utils.not_empty_string": {"arguments": {"trim_whitespace": False}}},
            ),
            format="dbt",
        )

        # The same test given in different forms is one constraint
        assert [(c.method, c.kwargs) for c in result.constraints] == [
            ("col_vals_not_blank", {"columns": "s", "na_pass": True}),
            ("col_vals_ne", {"columns": "s", "value": "", "na_pass": True}),
        ]
        assert result.warnings == []
        assert result.coverage == 1.0

    def test_imported_checks_match_dbt(self):
        tbl = pl.DataFrame({"s": ["a", "", "  ", None]})
        result = import_contract(
            self._schema(
                "dbt_utils.not_empty_string",
                {"dbt_utils.not_empty_string": {"trim_whitespace": False}},
            ),
            format="dbt",
        )

        validation = result.to_validate(data=tbl).interrogate()

        # Nulls pass; trimmed, `"  "` is empty too
        assert [s.n_failed for s in validation.validation_info] == [2, 1]

    def test_export_from_contract(self):
        contract = pb.Contract(
            name="m",
            steps=[
                pb.Step("col_vals_not_blank", columns="a", na_pass=True),
                pb.Step("col_vals_not_blank", columns="b"),
                pb.Step("col_vals_not_null", columns="b"),
                pb.Step("col_vals_ne", columns="c", value="", na_pass=True),
                pb.Step("col_vals_blank", columns="d"),
            ],
        )

        tests = {
            c["name"]: c["data_tests"]
            for c in export_contract(contract, format="dbt")["models"][0]["columns"]
        }

        assert tests == {
            "a": ["dbt_utils.not_empty_string"],
            # dbt's test lets nulls pass, so `not_null` is added (once)
            "b": ["not_null", "dbt_utils.not_empty_string"],
            "c": [{"dbt_utils.not_empty_string": {"trim_whitespace": False}}],
            # No dbt test checks that values are blank, so the step is left out
            "d": [],
        }

    def test_export_from_validate(self):
        validation = (
            pb.Validate(data=pl.DataFrame({"a": ["x"], "b": ["y"]}), tbl_name="m")
            .col_vals_not_blank(columns="a", na_pass=True)
            .col_vals_not_blank(columns="b")
        )

        columns = export_contract(validation, format="dbt")["models"][0]["columns"]

        assert [c["data_tests"] for c in columns] == [
            ["dbt_utils.not_empty_string"],
            ["not_null", "dbt_utils.not_empty_string"],
        ]

    def test_round_trip(self):
        original = self._schema(
            "dbt_utils.not_empty_string",
            {"dbt_utils.not_empty_string": {"trim_whitespace": False}},
        )

        contract = import_contract(original, format="dbt").to_contract(name="m")
        exported = export_contract(contract, format="dbt")

        assert (
            exported["models"][0]["columns"][0]["data_tests"]
            == original["models"][0]["columns"][0]["data_tests"]
        )


# ── ODCS adapter fixtures ────────────────────────────────────────────────────


@pytest.fixture
def odcs_v3_dict():
    """An ODCS v3 data contract as a dict."""
    return {
        "kind": "DataContract",
        "apiVersion": "v3.0.0",
        "info": {
            "title": "User Accounts",
            "description": "Contract for user account data",
        },
        "dataset": [
            {
                "table": "users",
                "columns": [
                    {
                        "column": "id",
                        "logicalType": "integer",
                        "isNullable": False,
                        "isUnique": True,
                    },
                    {
                        "column": "name",
                        "logicalType": "string",
                        "isNullable": False,
                    },
                    {
                        "column": "age",
                        "logicalType": "integer",
                        "minimum": 0,
                        "maximum": 150,
                    },
                    {
                        "column": "status",
                        "logicalType": "string",
                        "enum": ["active", "inactive", "pending"],
                    },
                    {
                        "column": "email",
                        "logicalType": "string",
                        "pattern": r"^[^@]+@[^@]+\.[^@]+$",
                    },
                ],
            }
        ],
    }


@pytest.fixture
def odcs_v2_dict():
    """An ODCS v2-style data contract as a dict."""
    return {
        "kind": "DataContract",
        "apiVersion": "v2.2.2",
        "datasetName": "orders",
        "description": "Order data contract",
        "dataset": [
            {
                "table": "orders",
                "columns": [
                    {
                        "column": "order_id",
                        "logicalType": "integer",
                        "isNullable": False,
                        "isPrimaryKey": True,
                    },
                    {
                        "column": "amount",
                        "logicalType": "float",
                        "minimum": 0,
                    },
                ],
            }
        ],
    }


class TestODCSImport:
    def test_import_from_dict_v3(self, odcs_v3_dict):
        result = import_contract(odcs_v3_dict, format="odcs")

        assert result.source_format == "odcs"
        assert result.source_version == "v3.0.0"
        assert len(result.columns) == 5
        assert result.metadata.get("title") == "User Accounts"
        assert result.metadata.get("description") == "Contract for user account data"

    def test_import_column_types(self, odcs_v3_dict):
        result = import_contract(odcs_v3_dict, format="odcs")
        col_map = dict(result.columns)
        assert col_map["id"] == "Int64"
        assert col_map["name"] == "String"
        assert col_map["age"] == "Int64"
        assert col_map["status"] == "String"
        assert col_map["email"] == "String"

    def test_import_not_null(self, odcs_v3_dict):
        result = import_contract(odcs_v3_dict, format="odcs")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert ("col_vals_not_null", {"columns": "id"}) in methods
        assert ("col_vals_not_null", {"columns": "name"}) in methods

    def test_import_unique(self, odcs_v3_dict):
        result = import_contract(odcs_v3_dict, format="odcs")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert ("rows_distinct", {"columns_subset": "id"}) in methods

    def test_import_min_max(self, odcs_v3_dict):
        result = import_contract(odcs_v3_dict, format="odcs")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert ("col_vals_ge", {"columns": "age", "value": 0, "na_pass": True}) in methods
        assert ("col_vals_le", {"columns": "age", "value": 150, "na_pass": True}) in methods

    def test_import_enum(self, odcs_v3_dict):
        result = import_contract(odcs_v3_dict, format="odcs")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert (
            "col_vals_in_set",
            {"columns": "status", "set": ["active", "inactive", "pending", None]},
        ) in methods

    def test_import_pattern(self, odcs_v3_dict):
        result = import_contract(odcs_v3_dict, format="odcs")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert (
            "col_vals_regex",
            {"columns": "email", "pattern": r"^[^@]+@[^@]+\.[^@]+$", "na_pass": True},
        ) in methods

    def test_import_v2(self, odcs_v2_dict):
        result = import_contract(odcs_v2_dict, format="odcs")
        assert result.source_format == "odcs"
        assert result.source_version == "v2.2.2"
        assert result.metadata.get("title") == "orders"

    def test_import_primary_key(self, odcs_v2_dict):
        result = import_contract(odcs_v2_dict, format="odcs")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert ("col_vals_not_null", {"columns": "order_id"}) in methods
        assert ("rows_distinct", {"columns_subset": "order_id"}) in methods

    def test_import_specific_table(self):
        doc = {
            "kind": "DataContract",
            "apiVersion": "v3.0.0",
            "info": {"title": "Multi"},
            "dataset": [
                {"table": "first", "columns": [{"column": "a", "logicalType": "string"}]},
                {"table": "second", "columns": [{"column": "b"}, {"column": "c"}]},
            ],
        }
        result = import_contract(doc, format="odcs", table="second")
        assert len(result.columns) == 2

    def test_import_table_not_found(self, odcs_v3_dict):
        with pytest.raises(ValueError, match="not found"):
            import_contract(odcs_v3_dict, format="odcs", table="nonexistent")

    def test_import_from_file_yaml(self, odcs_v3_dict):
        import yaml as _yaml

        with tempfile.NamedTemporaryFile(mode="w", suffix=".odcs.yml", delete=False) as f:
            _yaml.dump(odcs_v3_dict, f)
            f.flush()
            result = import_contract(f.name, format="odcs")

        assert result.source_format == "odcs"
        assert result.source_path == f.name

    def test_import_from_file_json(self, odcs_v3_dict):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".odcs.json", delete=False) as f:
            json.dump(odcs_v3_dict, f)
            f.flush()
            result = import_contract(f.name, format="odcs")

        assert result.source_format == "odcs"

    def test_import_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            import_contract("/nonexistent/contract.odcs.yml", format="odcs")

    def test_import_invalid_type(self):
        with pytest.raises(TypeError, match="must be a file path"):
            import_contract(12345, format="odcs")

    def test_auto_detect_odcs(self, odcs_v3_dict):
        result = import_contract(odcs_v3_dict)
        assert result.source_format == "odcs"

    def test_to_validate_end_to_end(self, odcs_v3_dict, simple_df):
        result = import_contract(odcs_v3_dict, format="odcs")
        validation = result.to_validate(data=simple_df)
        validation.interrogate()

    def test_no_dataset_raises(self):
        with pytest.raises(ValueError, match="No tables found"):
            import_contract({"kind": "DataContract", "apiVersion": "v3.0.0"}, format="odcs")

    @pytest.mark.parametrize("logical_type, value", [("string", "one"), ("integer", 1)])
    def test_minlength_warning(self, logical_type, value):
        doc = {
            "kind": "DataContract",
            "apiVersion": "v3.0.0",
            "info": {"title": "test"},
            "dataset": [
                {
                    "table": "t",
                    "columns": [
                        {"column": "name", "logicalType": logical_type, "minLength": value}
                    ],
                }
            ],
        }
        result = import_contract(doc, format="odcs")
        assert any("minLength" in w for w in result.warnings)
        assert result.coverage < 1.0


class TestODCSExport:
    def test_export_from_contract(self):
        contract = pb.Contract(
            name="test_contract",
            description="A test contract",
            schema=pb.Schema(id="Int64", name="String", age="Int64"),
            steps=[
                pb.Step("col_vals_not_null", columns="id"),
                pb.Step("rows_distinct", columns="id"),
                pb.Step("col_vals_ge", columns="age", value=0),
            ],
        )
        result = export_contract(contract, format="odcs")

        assert result["kind"] == "DataContract"
        assert result["apiVersion"] == "v3.0.2"
        assert (result["id"], result["name"]) == ("test_contract", "test_contract")
        assert (result["version"], result["status"]) == ("1.0.0", "active")
        assert result["description"] == {"purpose": "A test contract"}

        table = result["schema"][0]
        assert (table["name"], table["logicalType"]) == ("test_contract", "object")
        col_map = {c["name"]: c for c in table["properties"]}
        assert col_map["id"]["required"] is True
        assert col_map["id"]["unique"] is True
        assert col_map["id"]["logicalType"] == "integer"
        assert col_map["id"]["physicalType"] == "Int64"
        assert col_map["age"]["logicalTypeOptions"] == {"minimum": 0}

    def test_export_to_file_yaml(self):
        import yaml as _yaml

        contract = pb.Contract(name="file_test", schema=pb.Schema(x="Int64"), steps=[])
        with tempfile.NamedTemporaryFile(suffix=".odcs.yml", delete=False) as f:
            export_contract(contract, f.name, format="odcs")

        with open(f.name) as fh:
            data = _yaml.safe_load(fh)
        assert data["kind"] == "DataContract"

    def test_export_to_file_json(self):
        contract = pb.Contract(name="file_test", schema=pb.Schema(x="Int64"), steps=[])
        with tempfile.NamedTemporaryFile(suffix=".odcs.json", delete=False) as f:
            export_contract(contract, f.name, format="odcs")

        with open(f.name) as fh:
            data = json.load(fh)
        assert data["kind"] == "DataContract"

    def test_export_invalid_type_raises(self):
        with pytest.raises(TypeError, match="Expected a Validate or Contract"):
            export_contract("not a contract", format="odcs")


class TestODCSRoundTrip:
    def test_odcs_roundtrip(self):
        original = {
            "kind": "DataContract",
            "apiVersion": "v3.0.0",
            "info": {"title": "test"},
            "dataset": [
                {
                    "table": "users",
                    "columns": [
                        {
                            "column": "id",
                            "logicalType": "integer",
                            "isNullable": False,
                            "isUnique": True,
                        },
                        {"column": "age", "logicalType": "integer", "minimum": 0, "maximum": 150},
                        {"column": "status", "logicalType": "string", "enum": ["a", "b"]},
                    ],
                }
            ],
        }
        imported = import_contract(original, format="odcs")
        contract = imported.to_contract(name="roundtrip")
        exported = export_contract(contract, format="odcs")
        reimported = import_contract(exported, format="odcs")

        def _hashable_kwargs(kwargs):
            items = []
            for k, v in sorted(kwargs.items()):
                items.append((k, tuple(v) if isinstance(v, list) else v))
            return tuple(items)

        original_methods = {(c.method, _hashable_kwargs(c.kwargs)) for c in imported.constraints}
        roundtrip_methods = {(c.method, _hashable_kwargs(c.kwargs)) for c in reimported.constraints}
        assert original_methods == roundtrip_methods


# ---------------------------------------------------------------------------
# MappedConstraint.__repr__
# ---------------------------------------------------------------------------


def test_mapped_constraint_repr_no_kwargs():
    mc = MappedConstraint(method="col_vals_not_null")
    r = repr(mc)
    assert "MappedConstraint" in r
    assert "col_vals_not_null" in r


def test_mapped_constraint_repr_with_kwargs():
    mc = MappedConstraint(method="col_vals_gt", kwargs={"columns": "age", "value": 0})
    r = repr(mc)
    assert "col_vals_gt" in r
    assert "columns=" in r
    assert "value=" in r


# ---------------------------------------------------------------------------
# ContractImport.__repr__
# ---------------------------------------------------------------------------


def test_contract_import_repr():
    ci = ContractImport(
        source_format="test_fmt",
        columns=[("a", "Int64"), ("b", "String")],
        constraints=[MappedConstraint("col_vals_not_null", kwargs={"columns": "a"})],
        coverage=0.75,
    )
    r = repr(ci)
    assert "ContractImport" in r
    assert "test_fmt" in r
    assert "2" in r
    assert "75%" in r


# ---------------------------------------------------------------------------
# ContractImport.summary()
# ---------------------------------------------------------------------------


def test_summary_minimal():
    ci = ContractImport(source_format="fmt")
    s = ci.summary()
    assert "fmt" in s
    assert "Columns detected: 0" in s
    assert "Constraints mapped: 0" in s


def test_summary_with_source_path_and_version():
    ci = ContractImport(
        source_format="fmt",
        source_path="/some/file.yml",
        source_version="2.0",
        columns=[("x", "Int64")],
    )
    s = ci.summary()
    assert "/some/file.yml" in s
    assert "2.0" in s
    assert "Columns detected: 1" in s


def test_summary_with_warnings():
    ci = ContractImport(
        source_format="fmt",
        warnings=["unknown constraint foo", "another warning"],
        coverage=0.5,
    )
    s = ci.summary()
    assert "Warnings" in s
    assert "unknown constraint foo" in s
    assert "50%" in s


# ---------------------------------------------------------------------------
# ContractImport.to_python()
# ---------------------------------------------------------------------------


def test_to_python_basic():
    ci = ContractImport(
        source_format="fmt",
        columns=[("id", "Int64")],
        constraints=[MappedConstraint("col_vals_not_null", kwargs={"columns": "id"})],
    )
    code = ci.to_python()
    assert "import pointblank as pb" in code
    assert "col_schema_match" in code
    assert "col_vals_not_null" in code
    assert "interrogate()" in code


def test_to_python_runs_with_any_value():
    values = {
        "date": datetime.date(2023, 6, 1),
        "datetime": datetime.datetime(2023, 6, 1, 12, 30),
        "decimal": Decimal("2.5"),
        "float": float("inf"),
        "string": 'it\'s "é"',
    }
    ci = ContractImport(
        source_format="fmt",
        columns=[(name, None) for name in values],
        constraints=[
            MappedConstraint("col_vals_eq", kwargs={"columns": name, "value": value})
            for name, value in values.items()
        ],
    )
    code = ci.to_python()
    assert code.startswith("from decimal import Decimal\n\nimport pointblank as pb\n")

    tbl = pl.DataFrame({name: [value, None] for name, value in values.items()})
    namespace = {"data": tbl}
    exec(code, namespace)

    # The generated code finds the same as the import itself
    for validation in (namespace["validation"], ci.to_validate(tbl).interrogate()):
        assert validation.n_passed() == {i: 1 for i in range(1, 6)}
        assert validation.n_failed() == {i: 1 for i in range(1, 6)}


def test_to_python_with_the_dates_of_a_contract(tmp_path):
    path = tmp_path / "orders.yaml"
    path.write_text(
        """\
apiVersion: v3.0.2
kind: DataContract
id: orders
version: 1.0.0
status: active
schema:
  - name: orders
    properties:
      - name: placed_on
        logicalType: date
        logicalTypeOptions:
          minimum: 2023-06-01
""",
        encoding="utf-8",
    )
    result = import_contract(str(path), format="odcs")
    assert result.constraints[0].kwargs["value"] == datetime.date(2023, 6, 1)

    tbl = pl.DataFrame({"placed_on": [datetime.date(2023, 5, 31), datetime.date(2023, 6, 1)]})
    namespace = {"data": tbl}
    exec(result.to_python(), namespace)
    assert namespace["validation"].n_failed(i=2, scalar=True) == 1


@pytest.mark.parametrize("name", ["self", "columns", "tbl"])
def test_to_python_with_a_column_named_as_an_argument_of_schema(name):
    ci = ContractImport(source_format="fmt", columns=[(name, "Int64")])

    namespace = {"data": pl.DataFrame({name: [1]})}
    exec(ci.to_python(), namespace)
    assert namespace["validation"].all_passed()


def test_to_python_no_columns_no_constraints():
    ci = ContractImport(source_format="fmt")
    code = ci.to_python()
    assert "import pointblank as pb" in code
    assert "col_schema_match" not in code
    assert "interrogate()" in code


# ---------------------------------------------------------------------------
# ContractImport.to_yaml()
# ---------------------------------------------------------------------------


def test_to_yaml_basic():
    ci = ContractImport(
        source_format="fmt",
        columns=[("age", "Int64")],
        constraints=[MappedConstraint("col_vals_ge", kwargs={"columns": "age", "value": 0})],
    )
    yml = ci.to_yaml()
    assert yml.startswith("tbl: your_data\nsteps:\n")
    assert "col_schema_match" in yml
    assert "col_vals_ge" in yml


def test_to_yaml_no_typed_columns():
    ci = ContractImport(
        source_format="fmt",
        columns=[("age", None)],
        constraints=[MappedConstraint("col_vals_not_null", kwargs={"columns": "age"})],
    )
    yml = ci.to_yaml()
    assert "col_schema_match" not in yml
    assert "col_vals_not_null" in yml


@pytest.mark.parametrize(
    "fixture", ["json_schema_dict", "frictionless_schema_dict", "dbt_schema_dict", "odcs_v3_dict"]
)
def test_to_yaml_is_a_configuration(request, fixture):
    import yaml as _yaml

    ci = import_contract(request.getfixturevalue(fixture))
    yml = ci.to_yaml()

    pb.validate_yaml(yml)

    methods = ["col_schema_match", *(constraint.method for constraint in ci.constraints)]
    assert [next(iter(step)) for step in _yaml.safe_load(yml)["steps"]] == methods


def test_to_yaml_gives_the_same_results():
    # A column without a type, a set with a null, a bound, a pattern, and a key of two columns
    ci = import_contract(
        {
            "fields": [
                {"name": "id", "type": "integer", "constraints": {"required": True}},
                {"name": "code", "type": "string", "constraints": {"pattern": "[A-Z]+"}},
                {"name": "size", "type": "string", "constraints": {"enum": ["S", "M"]}},
                {"name": "score", "type": "number", "constraints": {"exclusiveMaximum": 100}},
                {"name": "note"},
            ],
            "primaryKey": ["id", "code"],
        }
    )
    tbl = pl.DataFrame(
        {
            "id": [1, 2, 2, None],
            "code": ["A", "B", "B", "c"],
            "size": ["S", "L", None, "M"],
            "score": [1.5, 100.0, None, 99.0],
            "note": ["x", None, "y", "z"],
        }
    )

    from_yaml = pb.yaml_interrogate(ci.to_yaml(), set_tbl=tbl)
    direct = ci.to_validate(tbl).interrogate()

    def results(validation):
        return [(s.assertion_type, s.column, s.n, s.n_failed) for s in validation.validation_info]

    assert results(from_yaml) == results(direct)
    assert [n_failed for *_, n_failed in results(from_yaml)] == [0, 1, 1, 1, 1, 0, 2]


# ---------------------------------------------------------------------------
# ContractImport.to_validate() — unknown method skipped with warning
# ---------------------------------------------------------------------------


def test_to_validate_unknown_method_adds_warning(simple_df):
    ci = ContractImport(
        source_format="fmt",
        constraints=[MappedConstraint("no_such_method_xyz", kwargs={"columns": "id"})],
    )
    ci.to_validate(data=simple_df)
    assert any("no_such_method_xyz" in w for w in ci.warnings)


# ---------------------------------------------------------------------------
# ContractImport.to_contract()
# ---------------------------------------------------------------------------


def test_to_contract_uses_metadata_description():
    ci = ContractImport(
        source_format="fmt",
        columns=[("id", "Int64")],
        constraints=[MappedConstraint("col_vals_not_null", kwargs={"columns": "id"})],
        metadata={"description": "My contract description"},
    )
    contract = ci.to_contract(name="meta_test")
    assert contract.description == "My contract description"


def test_to_contract_no_typed_columns_no_schema():
    ci = ContractImport(
        source_format="fmt",
        columns=[("id", None)],
        constraints=[],
    )
    contract = ci.to_contract()
    assert contract.schema is None


# ---------------------------------------------------------------------------
# ContractAdapter class-level attributes
# ---------------------------------------------------------------------------


def test_contract_adapter_defaults():
    adapter = ContractAdapter()
    assert adapter.format_name == ""
    assert adapter.file_extensions == []
    assert adapter.supports_import is True
    assert adapter.supports_export is True


# ---------------------------------------------------------------------------
# register_adapter — no format_name raises ValueError
# ---------------------------------------------------------------------------


def test_register_adapter_no_name_raises():
    with pytest.raises(ValueError, match="must have a `format_name`"):

        @register_adapter()
        class BadAdapter(ContractAdapter):
            format_name = ""


# ---------------------------------------------------------------------------
# register_adapter — used without parentheses (class passed directly)
# ---------------------------------------------------------------------------


def test_register_adapter_no_parens():
    @register_adapter
    class NoParensAdapter(ContractAdapter):
        format_name = "_test_no_parens_adapter"
        file_extensions = [".npa"]
        supports_export = False

    assert "_test_no_parens_adapter" in _ADAPTER_REGISTRY
    _ADAPTER_REGISTRY.pop("_test_no_parens_adapter", None)


# ---------------------------------------------------------------------------
# list_adapters() returns expected structure
# ---------------------------------------------------------------------------


def test_list_adapters_returns_known_format():
    result = list_adapters()
    assert isinstance(result, dict)
    assert "odcs" in result
    entry = result["odcs"]
    assert "class" in entry
    assert "file_extensions" in entry
    assert "supports_import" in entry
    assert "supports_export" in entry


# ---------------------------------------------------------------------------
# get_adapter — unknown format raises ValueError
# ---------------------------------------------------------------------------


def test_get_adapter_unknown_raises():
    with pytest.raises(ValueError, match="No adapter registered"):
        get_adapter("_no_such_format_xyz_")


# ---------------------------------------------------------------------------
# _detect_format — extension loop (file path ending in registered extension)
# ---------------------------------------------------------------------------


def test_detect_format_extension_loop():
    from pointblank.adapters._registry import _detect_format

    detected = _detect_format("myfile.odcs.json")
    assert detected == "odcs"


@pytest.mark.parametrize("name", ["orders.odcs.yml", "orders.odcs.yaml", "orders.ODCS.YML"])
def test_detect_format_longest_extension(name):
    from pointblank.adapters._registry import _detect_format

    # `.yml` and `.yaml` are extensions of the dbt adapter
    assert _detect_format(name) == "odcs"


def test_detect_format_longest_extension_before_content(tmp_path, dbt_schema_dict):
    import yaml as _yaml

    from pointblank.adapters._registry import _detect_format

    path = tmp_path / "orders.odcs.yml"
    path.write_text(_yaml.safe_dump(dbt_schema_dict), encoding="utf-8")

    assert _detect_format(str(path)) == "odcs"


@pytest.mark.parametrize("name", ["orders.odcs.yml", "orders.yml", "orders.yaml"])
def test_import_odcs_yaml_file_without_format(tmp_path, odcs_v3_dict, name):
    import yaml as _yaml

    path = tmp_path / name
    path.write_text(_yaml.safe_dump(odcs_v3_dict), encoding="utf-8")

    result = import_contract(str(path))

    assert result.source_format == "odcs"
    assert result.columns == import_contract(odcs_v3_dict).columns


@pytest.mark.parametrize("name", ["schema.yml", "schema.yaml"])
def test_import_dbt_yaml_file_without_format(tmp_path, dbt_schema_dict, name):
    import yaml as _yaml

    path = tmp_path / name
    path.write_text(_yaml.safe_dump(dbt_schema_dict), encoding="utf-8")

    assert import_contract(str(path)).source_format == "dbt"


def test_plain_extension_is_the_fallback(tmp_path):
    path = tmp_path / "schema.yml"

    # No adapter recognizes a file that isn't there, or one without models or sources
    with pytest.raises(FileNotFoundError, match="dbt schema file not found"):
        import_contract(str(path))

    path.write_text("version: 2", encoding="utf-8")
    with pytest.raises(ValueError, match="No models or source tables found"):
        import_contract(str(path))


def test_custom_adapter_with_a_yaml_extension():
    from pointblank.adapters._registry import _detect_format

    @register_adapter("_test_company_fmt")
    class CompanyAdapter(ContractAdapter):
        file_extensions = [".company.yaml"]

    try:
        assert _detect_format("orders.company.yaml") == "_test_company_fmt"
    finally:
        del _ADAPTER_REGISTRY["_test_company_fmt"]


# ---------------------------------------------------------------------------
# import_contract — auto-detect fails raises ValueError
# ---------------------------------------------------------------------------


def test_import_contract_auto_detect_fails():
    with pytest.raises(ValueError, match="Could not auto-detect format"):
        import_contract({"completely": "unknown"})


# ---------------------------------------------------------------------------
# import_contract — adapter that does not support import raises ValueError
# ---------------------------------------------------------------------------


def test_import_contract_adapter_no_import_support():
    @register_adapter("_test_no_import_fmt")
    class NoImportAdapter(ContractAdapter):
        format_name = "_test_no_import_fmt"
        supports_import = False

        @staticmethod
        def detect(source):
            return False

    try:
        with pytest.raises(ValueError, match="does not support import"):
            import_contract({"x": 1}, format="_test_no_import_fmt")
    finally:
        _ADAPTER_REGISTRY.pop("_test_no_import_fmt", None)


# ---------------------------------------------------------------------------
# export_contract — adapter that does not support export raises ValueError
# ---------------------------------------------------------------------------


def test_export_contract_adapter_no_export_support():
    @register_adapter("_test_no_export_fmt")
    class NoExportAdapter(ContractAdapter):
        format_name = "_test_no_export_fmt"
        supports_export = False

        @staticmethod
        def detect(source):
            return False

    contract = pb.Contract(name="x", schema=None, steps=[])
    try:
        with pytest.raises(ValueError, match="does not support export"):
            export_contract(contract, format="_test_no_export_fmt")
    finally:
        _ADAPTER_REGISTRY.pop("_test_no_export_fmt", None)


# ---------------------------------------------------------------------------
# Frictionless — additional coverage
# ---------------------------------------------------------------------------


class TestFrictionlessAdditional:
    def test_import_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            import_contract("/nonexistent/schema.json", format="frictionless")

    def test_import_invalid_type(self):
        with pytest.raises(TypeError, match="must be a file path"):
            import_contract(12345, format="frictionless")

    def test_export_invalid_type_raises(self):
        with pytest.raises(TypeError, match="Expected a Validate or Contract"):
            export_contract("not valid", format="frictionless")

    def test_detect_string_valid_json_file(self, frictionless_schema_dict):
        adapter = get_adapter("frictionless")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(frictionless_schema_dict, f)
            fname = f.name
        assert adapter.detect(fname) is True

    def test_detect_string_nonexistent(self):
        adapter = get_adapter("frictionless")
        assert adapter.detect("/nonexistent/file.json") is False

    def test_detect_resources_dict(self):
        adapter = get_adapter("frictionless")
        assert adapter.detect({"resources": [{"name": "x"}]}) is True

    def test_detect_no_fields_no_resources(self):
        adapter = get_adapter("frictionless")
        assert adapter.detect({"other": "data"}) is False

    def test_detect_invalid_json_file(self):
        adapter = get_adapter("frictionless")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("not valid json {{{")
            fname = f.name
        assert adapter.detect(fname) is False

    def test_detect_non_string_non_dict(self):
        adapter = get_adapter("frictionless")
        assert adapter.detect(42) is False

    def test_import_empty_resources_raises(self):
        with pytest.raises(ValueError, match="no resources"):
            import_contract({"resources": []}, format="frictionless")

    def test_import_resource_index_out_of_range(self, frictionless_datapackage_dict):
        with pytest.raises(IndexError, match="out of range"):
            import_contract(frictionless_datapackage_dict, format="frictionless", resource=99)

    def test_import_resource_invalid_key_type(self, frictionless_datapackage_dict):
        with pytest.raises(TypeError, match="resource must be str or int"):
            import_contract(frictionless_datapackage_dict, format="frictionless", resource=1.5)

    def test_import_resource_no_schema_fields(self):
        doc = {"resources": [{"name": "x", "schema": {"other_key": []}}]}
        with pytest.raises(ValueError, match="schema.fields"):
            import_contract(doc, format="frictionless")

    def test_import_neither_fields_nor_resources_raises(self):
        with pytest.raises(ValueError, match="neither"):
            import_contract({"something_else": True}, format="frictionless")

    def test_import_description_metadata(self):
        schema = {
            "fields": [{"name": "x", "type": "string"}],
            "description": "My table description",
        }
        result = import_contract(schema, format="frictionless")
        assert result.metadata.get("description") == "My table description"

    def test_import_composite_primary_key(self):
        schema = {
            "fields": [
                {"name": "a", "type": "integer"},
                {"name": "b", "type": "string"},
            ],
            "primaryKey": ["a", "b"],
        }
        result = import_contract(schema, format="frictionless")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert ("col_vals_not_null", {"columns": "a"}) in methods
        assert ("col_vals_not_null", {"columns": "b"}) in methods
        distinct = [c for c in result.constraints if c.method == "rows_distinct"]
        assert any(isinstance(c.kwargs.get("columns_subset"), list) for c in distinct)

    def test_import_field_any_type(self):
        schema = {"fields": [{"name": "x", "type": "any"}]}
        result = import_contract(schema, format="frictionless")
        col_map = dict(result.columns)
        assert col_map["x"] is None

    def test_export_from_validate(self, simple_df):
        v = pb.Validate(data=simple_df)
        v.col_vals_not_null(columns="id")
        v.col_vals_ge(columns="age", value=0)
        v.interrogate()
        result = export_contract(v, format="frictionless")
        assert "fields" in result
        field_names = [f["name"] for f in result["fields"]]
        assert "id" in field_names

    def test_export_from_validate_with_set(self, simple_df):
        v = pb.Validate(data=simple_df)
        v.col_vals_in_set(columns="status", set=["active", "inactive"])
        v.interrogate()
        result = export_contract(v, format="frictionless")
        assert "fields" in result

    def test_pb_dtype_to_frictionless_type_int(self):
        from pointblank.adapters._frictionless import _pb_dtype_to_frictionless_type

        assert _pb_dtype_to_frictionless_type("Int64") == "integer"

    def test_pb_dtype_to_frictionless_type_float(self):
        from pointblank.adapters._frictionless import _pb_dtype_to_frictionless_type

        assert _pb_dtype_to_frictionless_type("Float64") == "number"
        assert _pb_dtype_to_frictionless_type("Double") == "number"
        assert _pb_dtype_to_frictionless_type("Decimal") == "number"

    def test_pb_dtype_to_frictionless_type_string(self):
        from pointblank.adapters._frictionless import _pb_dtype_to_frictionless_type

        assert _pb_dtype_to_frictionless_type("String") == "string"
        assert _pb_dtype_to_frictionless_type("Utf8") == "string"
        assert _pb_dtype_to_frictionless_type("Object") == "string"

    def test_pb_dtype_to_frictionless_type_bool(self):
        from pointblank.adapters._frictionless import _pb_dtype_to_frictionless_type

        assert _pb_dtype_to_frictionless_type("Boolean") == "boolean"

    def test_pb_dtype_to_frictionless_type_datetime(self):
        from pointblank.adapters._frictionless import _pb_dtype_to_frictionless_type

        assert _pb_dtype_to_frictionless_type("Datetime") == "datetime"
        assert _pb_dtype_to_frictionless_type("Timestamp") == "datetime"

    def test_pb_dtype_to_frictionless_type_date(self):
        from pointblank.adapters._frictionless import _pb_dtype_to_frictionless_type

        assert _pb_dtype_to_frictionless_type("Date") == "date"

    def test_pb_dtype_to_frictionless_type_time(self):
        from pointblank.adapters._frictionless import _pb_dtype_to_frictionless_type

        assert _pb_dtype_to_frictionless_type("Time") == "time"

    def test_pb_dtype_to_frictionless_type_duration(self):
        from pointblank.adapters._frictionless import _pb_dtype_to_frictionless_type

        assert _pb_dtype_to_frictionless_type("Duration") == "duration"

    def test_pb_dtype_to_frictionless_type_unknown(self):
        from pointblank.adapters._frictionless import _pb_dtype_to_frictionless_type

        assert _pb_dtype_to_frictionless_type("UnknownType") is None

    def test_apply_step_to_fields_new_column(self):
        from pointblank.adapters._frictionless import _apply_step_to_fields

        fields = []
        field_map = {}
        _apply_step_to_fields("col_vals_not_null", {"columns": "new_col"}, field_map, fields)
        assert len(fields) == 1
        assert fields[0]["name"] == "new_col"
        assert fields[0]["constraints"]["required"] is True

    def test_apply_step_to_fields_list_columns(self):
        from pointblank.adapters._frictionless import _apply_step_to_fields

        fields = []
        field_map = {}
        _apply_step_to_fields("col_vals_not_null", {"columns": ["a", "b"]}, field_map, fields)
        assert len(fields) == 2

    def test_apply_step_to_fields_no_columns(self):
        from pointblank.adapters._frictionless import _apply_step_to_fields

        fields = []
        field_map = {}
        _apply_step_to_fields("col_vals_not_null", {}, field_map, fields)
        assert len(fields) == 0

    def test_apply_step_to_fields_invalid_column_type(self):
        from pointblank.adapters._frictionless import _apply_step_to_fields

        fields = []
        field_map = {}
        _apply_step_to_fields("col_vals_not_null", {"columns": 42}, field_map, fields)
        assert len(fields) == 0

    def test_apply_step_rows_distinct(self):
        from pointblank.adapters._frictionless import _apply_step_to_fields

        fields = [{"name": "id"}]
        field_map = {"id": fields[0]}
        _apply_step_to_fields("rows_distinct", {"columns_subset": "id"}, field_map, fields)
        assert fields[0]["constraints"]["unique"] is True

    def test_apply_step_col_vals_le(self):
        from pointblank.adapters._frictionless import _apply_step_to_fields

        fields = [{"name": "age"}]
        field_map = {"age": fields[0]}
        _apply_step_to_fields("col_vals_le", {"columns": "age", "value": 100}, field_map, fields)
        assert fields[0]["constraints"]["maximum"] == 100

    def test_apply_step_col_vals_in_set(self):
        from pointblank.adapters._frictionless import _apply_step_to_fields

        fields = [{"name": "status"}]
        field_map = {"status": fields[0]}
        _apply_step_to_fields(
            "col_vals_in_set", {"columns": "status", "set": ["a", "b"]}, field_map, fields
        )
        assert fields[0]["constraints"]["enum"] == ["a", "b"]

    def test_apply_step_col_vals_regex(self):
        from pointblank.adapters._frictionless import _apply_step_to_fields

        fields = [{"name": "email"}]
        field_map = {"email": fields[0]}
        _apply_step_to_fields(
            "col_vals_regex", {"columns": "email", "pattern": r"\S+@\S+"}, field_map, fields
        )
        assert fields[0]["constraints"]["pattern"] == r"^[\s\S]*(?:\S+@\S+)[\s\S]*$"

    def test_validate_step_kwargs(self):
        from pointblank.adapters._common import _validate_step_kwargs

        validation = (
            pb.Validate(data=pl.DataFrame({"x": [1], "s": ["a"]}))
            .col_vals_in_set(columns="s", set=["a", "b"])
            .col_vals_gt(columns="x", value=10, na_pass=True)
            .col_vals_regex(columns="s", pattern=r"\S+", inverse=True)
            .col_vals_between(columns="x", left=1, right=2, inclusive=(True, False))
            .col_vals_within_spec(columns="s", spec="email")
            .col_vals_not_null(columns="x", active=False)
        )
        steps = [_validate_step_kwargs(step) for step in validation.validation_info]

        assert steps[0]["columns"] == "s" and steps[0]["set"] == ["a", "b"]
        assert steps[1]["value"] == 10 and steps[1]["na_pass"] is True
        assert (steps[2]["pattern"], steps[2]["inverse"]) == (r"\S+", True)
        assert (steps[3]["left"], steps[3]["right"], steps[3]["inclusive"]) == (1, 2, (True, False))
        assert steps[4]["spec"] == "email"
        assert steps[5]["active"] is False and "value" not in steps[5]


# ---------------------------------------------------------------------------
# ODCS — additional coverage
# ---------------------------------------------------------------------------


class TestODCSAdditional:
    def test_normalize_odcs_type_with_precision(self):
        from pointblank.adapters._odcs import _normalize_odcs_type

        assert _normalize_odcs_type("varchar(255)") == "String"
        assert _normalize_odcs_type("numeric(10,2)") == "Float64"
        assert _normalize_odcs_type("TIMESTAMP_NTZ") == "Datetime"

    def test_detect_string_valid_yaml_file(self, odcs_v3_dict):
        import yaml as _yaml

        adapter = get_adapter("odcs")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            _yaml.dump(odcs_v3_dict, f)
            fname = f.name
        assert adapter.detect(fname) is True

    def test_detect_string_nonexistent(self):
        adapter = get_adapter("odcs")
        assert adapter.detect("/nonexistent/contract.yml") is False

    def test_detect_non_string_non_dict(self):
        adapter = get_adapter("odcs")
        assert adapter.detect(42) is False

    def test_detect_invalid_yaml_file(self):
        adapter = get_adapter("odcs")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write(": : }{{{")
            fname = f.name
        result = adapter.detect(fname)
        assert isinstance(result, bool)

    def test_detect_json_file(self, odcs_v3_dict):
        adapter = get_adapter("odcs")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(odcs_v3_dict, f)
            fname = f.name
        assert adapter.detect(fname) is True

    def test_is_odcs_apiversion_dataset(self):
        from pointblank.adapters._odcs import _is_odcs

        assert _is_odcs({"apiVersion": "v3.0.0", "dataset": []}) is True
        assert _is_odcs({"apiVersion": "v3.0.0", "schema": []}) is True
        assert _is_odcs({"something": "else"}) is False

    def test_schema_flat_list_v3(self):
        doc = {
            "kind": "DataContract",
            "apiVersion": "v3.0.0",
            "info": {"title": "test"},
            "schema": [
                {"column": "id", "logicalType": "integer"},
                {"column": "name", "logicalType": "string"},
            ],
        }
        result = import_contract(doc, format="odcs")
        assert len(result.columns) == 2
        col_map = dict(result.columns)
        assert col_map["id"] == "Int64"

    def test_import_values_field(self):
        doc = {
            "kind": "DataContract",
            "apiVersion": "v3.0.0",
            "info": {"title": "test"},
            "dataset": [
                {
                    "table": "t",
                    "columns": [
                        {"column": "status", "logicalType": "string", "values": ["a", "b", "c"]}
                    ],
                }
            ],
        }
        result = import_contract(doc, format="odcs")
        methods = [(c.method, c.kwargs) for c in result.constraints]
        assert ("col_vals_in_set", {"columns": "status", "set": ["a", "b", "c", None]}) in methods

    def test_import_checks_warning(self):
        doc = {
            "kind": "DataContract",
            "apiVersion": "v3.0.0",
            "info": {"title": "test"},
            "dataset": [
                {
                    "table": "t",
                    "columns": [
                        {
                            "column": "x",
                            "logicalType": "integer",
                            "checks": [{"name": "custom_check", "value": 0}],
                        }
                    ],
                }
            ],
        }
        result = import_contract(doc, format="odcs")
        assert any("custom check" in w for w in result.warnings)
        assert result.coverage < 1.0

    def test_import_maxlength(self):
        doc = {
            "kind": "DataContract",
            "apiVersion": "v3.0.0",
            "info": {"title": "test"},
            "dataset": [
                {
                    "table": "t",
                    "columns": [{"column": "name", "logicalType": "string", "maxLength": 100}],
                }
            ],
        }
        result = import_contract(doc, format="odcs")
        assert [c.kwargs for c in result.constraints] == [
            {"columns": "name", "max_val": 100, "na_pass": True}
        ]
        assert result.warnings == []

    def test_import_table_by_name_key(self):
        doc = {
            "kind": "DataContract",
            "apiVersion": "v3.0.0",
            "info": {"title": "test"},
            "dataset": [
                {"name": "first_table", "columns": [{"column": "a", "logicalType": "string"}]},
            ],
        }
        result = import_contract(doc, format="odcs", table="first_table")
        assert len(result.columns) == 1

    def test_import_doc_not_dict_raises(self):
        import yaml as _yaml

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write("- item1\n- item2\n")
            fname = f.name
        with pytest.raises(ValueError, match="must be a YAML/JSON mapping"):
            import_contract(fname, format="odcs")

    def test_export_from_validate(self, simple_df):
        v = pb.Validate(data=simple_df)
        v.col_vals_not_null(columns="id")
        v.col_vals_ge(columns="age", value=0)
        v.interrogate()
        result = export_contract(v, format="odcs")
        assert result["kind"] == "DataContract"
        assert result["id"] == "validation"
        table = result["schema"][0]
        col_map = {c["name"]: c for c in table["properties"]}
        assert col_map["id"]["required"] is True
        assert col_map["age"]["logicalTypeOptions"] == {"minimum": 0}

    def test_export_from_validate_in_set(self, simple_df):
        v = pb.Validate(data=simple_df)
        v.col_vals_in_set(columns="status", set=["active", "inactive"])
        v.col_vals_regex(columns="email", pattern=r".+@.+")
        v.col_vals_le(columns="age", value=150)
        v.interrogate()
        result = export_contract(v, format="odcs")
        assert result["kind"] == "DataContract"

    def test_pb_dtype_to_odcs_type_all_branches(self):
        from pointblank.adapters._odcs import _pb_dtype_to_odcs_type

        assert _pb_dtype_to_odcs_type("Int64") == "integer"
        assert _pb_dtype_to_odcs_type("Float64") == "number"
        assert _pb_dtype_to_odcs_type("Double") == "number"
        assert _pb_dtype_to_odcs_type("Decimal") == "number"
        assert _pb_dtype_to_odcs_type("String") == "string"
        assert _pb_dtype_to_odcs_type("Utf8") == "string"
        assert _pb_dtype_to_odcs_type("Object") == "string"
        assert _pb_dtype_to_odcs_type("Boolean") == "boolean"
        # ODCS v3.0 has the logical type `date` for dates and timestamps, and none for times
        assert _pb_dtype_to_odcs_type("Datetime") == "date"
        assert _pb_dtype_to_odcs_type("Timestamp") == "date"
        assert _pb_dtype_to_odcs_type("Date") == "date"
        assert _pb_dtype_to_odcs_type("Time") is None
        assert _pb_dtype_to_odcs_type("List(Int64)") is None
        assert _pb_dtype_to_odcs_type("UnknownType") is None

    def test_apply_step_to_odcs_properties(self):
        from pointblank.adapters._odcs import _apply_step_to_odcs_properties

        properties = []
        prop_map = {}
        for method, kwargs in [
            ("col_vals_not_null", {"columns": ["a"]}),
            ("rows_distinct", {"columns": ["a"]}),
            ("col_vals_in_set", {"columns": ["b"], "set": ["x", "y"]}),
            ("col_vals_regex", {"columns": ["c"], "pattern": r"\d+"}),
            ("col_vals_gt", {"columns": ["d"], "value": 0}),
            ("col_vals_le", {"columns": ["d"], "value": 100}),
            (
                "col_vals_between",
                {"columns": ["e"], "left": 1, "right": 2, "inclusive": (True, False)},
            ),
            ("col_vals_not_null", {"columns": ["f", "g"]}),
            ("col_vals_not_null", {}),
            # ODCS v3.0 has no rule for the values of several columns being distinct together
            ("rows_distinct", {"columns": ["a", "b"]}),
        ]:
            _apply_step_to_odcs_properties(method, kwargs, prop_map, properties)

        assert [p["name"] for p in properties] == ["a", "b", "c", "d", "e", "f", "g"]
        assert prop_map["a"] == {"name": "a", "required": True, "unique": True}
        assert prop_map["b"]["quality"] == [
            {"type": "library", "rule": "validValues", "validValues": ["x", "y"]}
        ]
        assert prop_map["c"]["logicalTypeOptions"] == {"pattern": r"\d+"}
        assert prop_map["d"]["logicalTypeOptions"] == {
            "minimum": 0,
            "exclusiveMinimum": True,
            "maximum": 100,
        }
        assert prop_map["e"]["logicalTypeOptions"] == {
            "minimum": 1,
            "maximum": 2,
            "exclusiveMaximum": True,
        }
        assert "unique" not in prop_map["b"]


# ---------------------------------------------------------------------------
# dbt — additional coverage
# ---------------------------------------------------------------------------


class TestDbtAdditional:
    def test_normalize_dbt_type_with_precision(self):
        from pointblank.adapters._dbt import _normalize_dbt_type

        assert _normalize_dbt_type("varchar(256)") == "String"
        assert _normalize_dbt_type("numeric(10,2)") == "Float64"
        assert _normalize_dbt_type("TIMESTAMP_NTZ") == "Datetime"

    def test_detect_string_valid_yaml_file(self, dbt_schema_dict):
        import yaml as _yaml

        adapter = get_adapter("dbt")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            _yaml.dump(dbt_schema_dict, f)
            fname = f.name
        assert adapter.detect(fname) is True

    def test_detect_string_nonexistent(self):
        adapter = get_adapter("dbt")
        assert adapter.detect("/nonexistent/schema.yml") is False

    def test_detect_non_string_non_dict(self):
        adapter = get_adapter("dbt")
        assert adapter.detect(42) is False

    def test_detect_invalid_yaml_file(self):
        adapter = get_adapter("dbt")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write(": : }{{{")
            fname = f.name
        result = adapter.detect(fname)
        assert isinstance(result, bool)

    def test_is_dbt_schema_models(self):
        from pointblank.adapters._dbt import _is_dbt_schema

        assert _is_dbt_schema({"models": []}) is True

    def test_is_dbt_schema_sources(self):
        from pointblank.adapters._dbt import _is_dbt_schema

        assert _is_dbt_schema({"sources": []}) is True

    def test_is_dbt_schema_false(self):
        from pointblank.adapters._dbt import _is_dbt_schema

        assert _is_dbt_schema({"other": "data"}) is False

    def test_import_doc_not_dict_raises(self):
        import yaml as _yaml

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write("- item1\n- item2\n")
            fname = f.name
        with pytest.raises(ValueError, match="must be a YAML mapping"):
            import_contract(fname, format="dbt")

    def test_import_unknown_string_test_warning(self):
        doc = {
            "version": 2,
            "models": [
                {
                    "name": "test_model",
                    "columns": [{"name": "col", "data_tests": ["not_null", "some_custom_test"]}],
                }
            ],
        }
        result = import_contract(doc, format="dbt")
        assert any("some_custom_test" in w for w in result.warnings)

    def test_import_dict_test_not_null(self):
        doc = {
            "version": 2,
            "models": [
                {"name": "m", "columns": [{"name": "col", "data_tests": [{"not_null": {}}]}]}
            ],
        }
        result = import_contract(doc, format="dbt")
        methods = [c.method for c in result.constraints]
        assert "col_vals_not_null" in methods

    def test_import_dict_test_unique(self):
        doc = {
            "version": 2,
            "models": [{"name": "m", "columns": [{"name": "col", "data_tests": [{"unique": {}}]}]}],
        }
        result = import_contract(doc, format="dbt")
        methods = [c.method for c in result.constraints]
        assert "rows_distinct" in methods

    def test_import_dict_test_unknown_warns(self):
        doc = {
            "version": 2,
            "models": [
                {
                    "name": "m",
                    "columns": [{"name": "col", "data_tests": [{"custom_test": {"param": "val"}}]}],
                }
            ],
        }
        result = import_contract(doc, format="dbt")
        assert any("custom_test" in w for w in result.warnings)

    def test_import_unrecognized_test_format(self):
        doc = {
            "version": 2,
            "models": [{"name": "m", "columns": [{"name": "col", "data_tests": [42]}]}],
        }
        result = import_contract(doc, format="dbt")
        assert any("unrecognized" in w.lower() for w in result.warnings)

    def test_import_model_level_unique_combo(self):
        doc = {
            "version": 2,
            "models": [
                {
                    "name": "m",
                    "columns": [{"name": "a"}, {"name": "b"}],
                    "data_tests": [{"unique": {"combination_of_columns": ["a", "b"]}}],
                }
            ],
        }
        result = import_contract(doc, format="dbt")
        distinct = [c for c in result.constraints if c.method == "rows_distinct"]
        assert len(distinct) == 1
        assert distinct[0].kwargs["columns_subset"] == ["a", "b"]

    def test_import_model_level_unique_columns_key(self):
        doc = {
            "version": 2,
            "models": [
                {
                    "name": "m",
                    "columns": [{"name": "a"}, {"name": "b"}],
                    "data_tests": [{"unique": {"columns": ["a", "b"]}}],
                }
            ],
        }
        result = import_contract(doc, format="dbt")
        distinct = [c for c in result.constraints if c.method == "rows_distinct"]
        assert len(distinct) == 1

    def test_import_model_level_unique_no_columns_warns(self):
        doc = {
            "version": 2,
            "models": [
                {
                    "name": "m",
                    "columns": [{"name": "a"}],
                    "data_tests": [{"unique": {}}],
                }
            ],
        }
        result = import_contract(doc, format="dbt")
        assert any("no columns" in w.lower() for w in result.warnings)

    def test_import_model_level_unknown_test(self):
        doc = {
            "version": 2,
            "models": [
                {
                    "name": "m",
                    "columns": [{"name": "a"}],
                    "data_tests": [{"custom_model_test": {"param": "val"}}],
                }
            ],
        }
        result = import_contract(doc, format="dbt")
        assert any("custom_model_test" in w for w in result.warnings)

    def test_import_model_level_non_dict_test(self):
        doc = {
            "version": 2,
            "models": [
                {
                    "name": "m",
                    "columns": [{"name": "a"}],
                    "data_tests": ["simple_model_test"],
                }
            ],
        }
        result = import_contract(doc, format="dbt")
        assert any("skipped" in w.lower() for w in result.warnings)

    def test_export_from_validate(self, simple_df):
        v = pb.Validate(data=simple_df)
        v.col_vals_not_null(columns="id")
        v.col_vals_in_set(columns="status", set=["active", "inactive"])
        v.interrogate()
        result = export_contract(v, format="dbt")
        assert result["version"] == 2
        assert len(result["models"]) == 1
        model = result["models"][0]
        assert "columns" in model

    def test_export_from_validate_extra_steps(self, simple_df):
        v = pb.Validate(data=simple_df)
        v.col_vals_ge(columns="age", value=0)
        v.col_vals_le(columns="age", value=200)
        v.interrogate()
        result = export_contract(v, format="dbt")
        assert result["version"] == 2

    def test_pb_dtype_to_dbt_type_all_branches(self):
        from pointblank.adapters._dbt import _pb_dtype_to_dbt_type

        assert _pb_dtype_to_dbt_type("Int64") == "integer"
        assert _pb_dtype_to_dbt_type("Float64") == "float"
        assert _pb_dtype_to_dbt_type("Double") == "float"
        assert _pb_dtype_to_dbt_type("Decimal") == "float"
        assert _pb_dtype_to_dbt_type("String") == "string"
        assert _pb_dtype_to_dbt_type("Utf8") == "string"
        assert _pb_dtype_to_dbt_type("Object") == "string"
        assert _pb_dtype_to_dbt_type("Boolean") == "boolean"
        assert _pb_dtype_to_dbt_type("Datetime") == "timestamp"
        assert _pb_dtype_to_dbt_type("Timestamp") == "timestamp"
        assert _pb_dtype_to_dbt_type("Date") == "date"
        assert _pb_dtype_to_dbt_type("Time") == "time"
        # A dtype of another kind has no dbt type (rather than being called a string)
        assert _pb_dtype_to_dbt_type("Duration") is None
        assert _pb_dtype_to_dbt_type("List(Int64)") is None
        assert _pb_dtype_to_dbt_type("UnknownType") is None

    def test_apply_step_to_dbt_columns_not_null(self):
        from pointblank.adapters._dbt import _apply_step_to_dbt_columns

        columns = []
        col_map = {}
        _apply_step_to_dbt_columns("col_vals_not_null", {"columns": "a"}, col_map, columns)
        assert "not_null" in col_map["a"]["data_tests"]

    def test_apply_step_to_dbt_columns_distinct(self):
        from pointblank.adapters._dbt import _apply_step_to_dbt_columns

        columns = []
        col_map = {}
        _apply_step_to_dbt_columns("rows_distinct", {"columns_subset": "a"}, col_map, columns)
        assert "unique" in col_map["a"]["data_tests"]

    def test_apply_step_to_dbt_columns_in_set(self):
        from pointblank.adapters._dbt import _apply_step_to_dbt_columns

        columns = []
        col_map = {}
        _apply_step_to_dbt_columns(
            "col_vals_in_set", {"columns": "b", "set": ["x", "y"]}, col_map, columns
        )
        tests = col_map["b"]["data_tests"]
        assert any(isinstance(t, dict) and "accepted_values" in t for t in tests)

    def test_apply_step_no_columns(self):
        from pointblank.adapters._dbt import _apply_step_to_dbt_columns

        columns = []
        col_map = {}
        _apply_step_to_dbt_columns("col_vals_not_null", {}, col_map, columns)
        assert len(columns) == 0

    def test_apply_step_list_columns(self):
        from pointblank.adapters._dbt import _apply_step_to_dbt_columns

        columns = []
        col_map = {}
        _apply_step_to_dbt_columns("col_vals_not_null", {"columns": ["a", "b"]}, col_map, columns)
        assert len(columns) == 2

    def test_apply_step_invalid_column_type(self):
        from pointblank.adapters._dbt import _apply_step_to_dbt_columns

        columns = []
        col_map = {}
        _apply_step_to_dbt_columns("col_vals_not_null", {"columns": 42}, col_map, columns)
        assert len(columns) == 0

    def test_apply_step_not_null_no_duplicate(self):
        from pointblank.adapters._dbt import _apply_step_to_dbt_columns

        columns = []
        col_map = {}
        _apply_step_to_dbt_columns("col_vals_not_null", {"columns": "a"}, col_map, columns)
        _apply_step_to_dbt_columns("col_vals_not_null", {"columns": "a"}, col_map, columns)
        assert col_map["a"]["data_tests"].count("not_null") == 1

    def test_apply_step_unique_no_duplicate(self):
        from pointblank.adapters._dbt import _apply_step_to_dbt_columns

        columns = []
        col_map = {}
        _apply_step_to_dbt_columns("rows_distinct", {"columns_subset": "a"}, col_map, columns)
        _apply_step_to_dbt_columns("rows_distinct", {"columns_subset": "a"}, col_map, columns)
        assert col_map["a"]["data_tests"].count("unique") == 1

    def test_apply_step_multi_column_distinct_is_a_model_test(self):
        from pointblank.adapters._dbt import _apply_step_to_dbt_columns

        columns = []
        col_map = {}
        model_tests = []
        for _ in range(2):
            _apply_step_to_dbt_columns(
                "rows_distinct", {"columns": ["a", "b"]}, col_map, columns, model_tests
            )
        assert columns == []
        assert model_tests == [
            {"dbt_utils.unique_combination_of_columns": {"combination_of_columns": ["a", "b"]}}
        ]


# ---------------------------------------------------------------------------
# Rules that are exported and imported as they are
# ---------------------------------------------------------------------------

EXPORT_FORMATS = ["json_schema", "frictionless", "dbt", "odcs"]


def _json_props(doc):
    return doc["properties"]


def _frictionless_fields(doc):
    return {f["name"]: f.get("constraints", {}) for f in doc["fields"]}


def _odcs_props(doc):
    return {p["name"]: p for p in doc["schema"][0]["properties"]}


def _dbt_columns(doc):
    return {c["name"]: c.get("data_tests", []) for c in doc["models"][0]["columns"]}


def _import_methods(source, fmt, **kwargs):
    result = import_contract(source, format=fmt, **kwargs)
    return [(c.method, c.kwargs) for c in result.constraints], result


class TestExportedRules:
    @pytest.mark.parametrize("reverse", [False, True])
    def test_strictest_bounds_of_several_steps(self, reverse):
        steps = [
            pb.Step("col_vals_ge", columns=["x", "y"], value=18),
            pb.Step("col_vals_le", columns="x", value=65),
            pb.Step("col_vals_between", columns="x", left=0, right=120),
            pb.Step("col_vals_ge", columns="x", value=-1.5),
            # Of two equal bounds, the exclusive one is stricter
            pb.Step("col_vals_gt", columns="y", value=18),
            pb.Step("col_vals_lt", columns="y", value=100),
            pb.Step("col_vals_between", columns="y", left=5, right=99, inclusive=(False, False)),
        ]
        contract = pb.Contract(name="t", steps=steps[::-1] if reverse else steps)
        expected = {
            "x": {"minimum": 18, "maximum": 65},
            "y": {"minimum": 18, "exclusiveMinimum": 18, "exclusiveMaximum": 99},
        }

        assert _json_props(export_contract(contract, format="json_schema")) == expected
        assert _frictionless_fields(export_contract(contract, format="frictionless")) == expected

        props = _odcs_props(export_contract(contract, format="odcs"))
        assert props["x"]["logicalTypeOptions"] == {"minimum": 18, "maximum": 65}
        assert props["y"]["logicalTypeOptions"] == {
            "minimum": 18,
            "exclusiveMinimum": True,
            "maximum": 99,
            "exclusiveMaximum": True,
        }

    def test_exclusive_bounds_of_between(self):
        contract = pb.Contract(
            name="t",
            steps=[
                pb.Step("col_vals_between", columns="x", left=0, right=10, inclusive=(False, True)),
                pb.Step("col_vals_between", columns="y", left=0, right=10, inclusive=(True, False)),
                pb.Step("col_vals_gt", columns="z", value=0),
            ],
        )

        props = _json_props(export_contract(contract, format="json_schema"))
        assert props["x"] == {"exclusiveMinimum": 0, "maximum": 10}
        assert props["y"] == {"minimum": 0, "exclusiveMaximum": 10}

        fields = _frictionless_fields(export_contract(contract, format="frictionless"))
        assert fields["x"] == {"exclusiveMinimum": 0, "maximum": 10}
        assert fields["z"] == {"exclusiveMinimum": 0}

        props = _odcs_props(export_contract(contract, format="odcs"))
        assert props["x"]["logicalTypeOptions"] == {
            "minimum": 0,
            "maximum": 10,
            "exclusiveMinimum": True,
        }

    def test_string_lengths(self):
        tbl = pl.DataFrame({"a": ["x"], "b": ["y"], "c": ["z"]})
        validation = (
            pb.Validate(data=tbl)
            .col_vals_str_len(columns="a", min_val=1, max_val=5)
            .col_vals_str_len(columns="b", max_val=5)
            # The strictest bounds are kept
            .col_vals_str_len(columns="c", min_val=0, max_val=9)
            .col_vals_str_len(columns="c", min_val=1)
            .col_vals_str_len(columns="c", min_val=0, max_val=10)
        )
        expected = {
            "a": {"minLength": 1, "maxLength": 5},
            "b": {"maxLength": 5},
            "c": {"minLength": 1, "maxLength": 9},
        }

        assert _json_props(export_contract(validation, format="json_schema")) == expected
        assert _frictionless_fields(export_contract(validation, format="frictionless")) == expected
        props = _odcs_props(export_contract(validation, format="odcs"))
        assert {name: prop["logicalTypeOptions"] for name, prop in props.items()} == expected

    @pytest.mark.parametrize("fmt", EXPORT_FORMATS)
    def test_steps_that_dont_check_the_values_as_they_are_are_left_out(self, fmt):
        tbl = pl.DataFrame({"x": [1, 2], "g": ["a", "b"], "s": ["a", "b"]})
        validation = (
            pb.Validate(data=tbl, tbl_name="t")
            .col_vals_not_null(columns="x", pre=lambda df: df)
            .col_vals_not_null(columns="x", segments="g")
            .col_vals_not_null(columns="x", active=False)
            .col_vals_gt(columns="x", value=0, missing=pb.MissingSpec(reasons={-99: "refused"}))
            # A pattern that the values must not match, and a bound that's another column
            .col_vals_regex(columns="s", pattern="^a", inverse=True)
            .col_vals_gt(columns="x", value=pb.col("g"))
        )
        contract = pb.Contract(
            name="t",
            steps=[
                pb.Step("col_vals_not_null", columns="x", pre=lambda df: df),
                pb.Step("col_vals_not_null", columns="x", segments="g"),
                pb.Step("col_vals_not_null", columns="x", active=False),
                pb.Step("col_vals_regex", columns="s", pattern="^a", inverse=True),
                pb.Step("col_vals_gt", columns="x", value=pb.col("g")),
            ],
        )

        for source in (validation, contract):
            doc = export_contract(source, format=fmt)
            if fmt == "json_schema":
                assert doc.get("required", []) == []
                assert all(prop == {} for prop in doc["properties"].values())
            elif fmt == "frictionless":
                assert all(not c for c in _frictionless_fields(doc).values())
            elif fmt == "dbt":
                assert all(not tests for tests in _dbt_columns(doc).values())
            else:
                assert all(set(p) == {"name"} for p in _odcs_props(doc).values())

    @pytest.mark.parametrize("fmt", EXPORT_FORMATS)
    def test_validate_with_rows_distinct_and_a_pattern(self, fmt):
        tbl = pl.DataFrame({"a": [1, 2], "b": [1, 2], "s": ["x", "y"]})
        validation = (
            pb.Validate(data=tbl, tbl_name="t")
            .rows_distinct()
            .rows_distinct(columns_subset=["a", "b"])
            .rows_distinct(columns_subset="a")
            .col_vals_regex(columns="s", pattern="^[xy]$")
        )

        doc = export_contract(validation, format=fmt)

        if fmt == "json_schema":
            assert doc["properties"]["s"] == {"pattern": "^[xy]$"}
        elif fmt == "frictionless":
            fields = _frictionless_fields(doc)
            assert fields["a"] == {"unique": True}
            assert fields["s"] == {"pattern": "^[xy]$"}
            assert "unique" not in fields.get("b", {})
        elif fmt == "dbt":
            model = doc["models"][0]
            assert _dbt_columns(doc)["a"] == ["unique"]
            assert model["data_tests"] == [
                {"dbt_utils.unique_combination_of_columns": {"combination_of_columns": ["a", "b"]}}
            ]
        else:
            props = _odcs_props(doc)
            assert props["a"]["unique"] is True
            assert "unique" not in props.get("b", {})
            assert props["s"]["logicalTypeOptions"] == {"pattern": "^[xy]$"}

    @pytest.mark.parametrize("fmt", EXPORT_FORMATS)
    def test_sets_are_written_as_lists(self, fmt, tmp_path):
        import yaml as _yaml

        contract = pb.Contract(
            name="t",
            steps=[
                pb.Step("col_vals_in_set", columns="s", set=("a", "b")),
                pb.Step("col_vals_in_set", columns="u", set={"b", "a"}),
            ],
        )
        path = tmp_path / "contract.yml"
        export_contract(contract, str(path), format=fmt)

        # Plain YAML, without Python tags
        text = path.read_text()
        assert "!!python" not in text
        doc = _yaml.safe_load(text)

        reimported = import_contract(doc, format=fmt)
        sets = [c.kwargs["set"] for c in reimported.constraints if c.method == "col_vals_in_set"]
        assert sets == [["a", "b", None], ["a", "b", None]]

    def test_dbt_dtypes(self):
        contract = pb.Contract(
            name="t",
            schema=pb.Schema(
                columns=[("a", "Int64"), ("b", "List(Int64)"), ("c", "Datetime(time_unit='us')")]
            ),
        )
        columns = export_contract(contract, format="dbt")["models"][0]["columns"]

        assert columns == [
            {"name": "a", "data_type": "integer"},
            {"name": "b"},
            {"name": "c", "data_type": "timestamp"},
        ]

    def test_odcs_document(self):
        contract = pb.Contract(
            name="orders",
            version="2.1.0",
            schema=pb.Schema(columns=[("id", "Int64"), ("tags", "List(String)")]),
            steps=[
                pb.Step("col_vals_not_null", columns="id"),
                pb.Step("col_vals_in_set", columns="tags", set=["a"]),
            ],
        )
        doc = export_contract(contract, format="odcs")

        assert {k: doc[k] for k in ("apiVersion", "kind", "id", "version", "status")} == {
            "apiVersion": "v3.0.2",
            "kind": "DataContract",
            "id": "orders",
            "version": "2.1.0",
            "status": "active",
        }
        assert doc["schema"][0]["properties"] == [
            {"name": "id", "logicalType": "integer", "physicalType": "Int64", "required": True},
            {
                "name": "tags",
                "physicalType": "List(String)",
                "quality": [{"type": "library", "rule": "validValues", "validValues": ["a"]}],
            },
        ]

    @pytest.mark.parametrize("fmt", ["json_schema", "frictionless", "odcs"])
    def test_round_trip(self, fmt):
        contract = pb.Contract(
            name="t",
            schema=pb.Schema(columns=[("x", "Int64"), ("s", "String")]),
            steps=[
                pb.Step("col_vals_not_null", columns="x"),
                pb.Step("col_vals_gt", columns="x", value=0),
                pb.Step("col_vals_le", columns="x", value=10),
                pb.Step("col_vals_in_set", columns="s", set=["a", "b"]),
                pb.Step("col_vals_regex", columns="s", pattern="^[ab]$"),
            ],
        )

        methods, result = _import_methods(export_contract(contract, format=fmt), fmt)

        assert result.warnings == []
        assert sorted(methods, key=repr) == sorted(
            [
                ("col_vals_not_null", {"columns": "x"}),
                ("col_vals_gt", {"columns": "x", "value": 0, "na_pass": True}),
                ("col_vals_le", {"columns": "x", "value": 10, "na_pass": True}),
                ("col_vals_in_set", {"columns": "s", "set": ["a", "b", None]}),
                ("col_vals_regex", {"columns": "s", "pattern": "^[ab]$", "na_pass": True}),
            ],
            key=repr,
        )


@pytest.mark.parametrize(
    ("dtype", "kind"),
    [
        ("Int64", "integer"),
        ("UInt8", "integer"),
        ("bigint", "integer"),
        ("LongType()", "integer"),
        ("Float64", "number"),
        ("decimal(10, 2)", "number"),
        ("String", "string"),
        ("varchar(255)", "string"),
        ("Categorical(ordering='physical')", "string"),
        ("Boolean", "boolean"),
        ("Datetime(time_unit='us', time_zone=None)", "datetime"),
        ("datetime64[ns]", "datetime"),
        ("timestamp with time zone", "datetime"),
        ("Date", "date"),
        ("Time", "time"),
        ("Duration(time_unit='us')", "duration"),
        ("interval", "duration"),
        ("List(Int64)", None),
        ("Struct({'a': Int64})", None),
        ("Array(Int64, shape=(2,))", None),
        ("Binary", None),
        ("Null", None),
        ("pointstring", None),
    ],
)
def test_dtype_kinds(dtype, kind):
    from pointblank.adapters._common import _dtype_kind

    assert _dtype_kind(dtype) == kind


class TestImportedRules:
    def test_json_schema_rules_let_nulls_pass(self):
        schema = {
            "type": "object",
            "required": ["id"],
            "properties": {
                "id": {"type": "integer"},
                "age": {"type": "integer", "minimum": 0},
                "status": {"enum": ["a", "b"]},
                "email": {"type": "string", "format": "email", "pattern": "@"},
            },
        }
        tbl = pl.DataFrame(
            {"id": [1, 2], "age": [5, None], "status": ["a", None], "email": ["x@y.io", None]}
        )

        validation = import_contract(schema, format="json_schema").to_validate(tbl).interrogate()

        assert validation.all_passed()

    def test_json_schema_draft_4_exclusive_bounds(self):
        schema = {
            "type": "object",
            "properties": {
                "x": {"minimum": 0, "exclusiveMinimum": True, "maximum": 9},
                "y": {"maximum": 9, "exclusiveMaximum": True},
                "z": {"minimum": 0, "exclusiveMinimum": False},
            },
        }

        methods, result = _import_methods(schema, "json_schema")

        assert methods == [
            ("col_vals_gt", {"columns": "x", "value": 0, "na_pass": True}),
            ("col_vals_le", {"columns": "x", "value": 9, "na_pass": True}),
            ("col_vals_lt", {"columns": "y", "value": 9, "na_pass": True}),
            ("col_vals_ge", {"columns": "z", "value": 0, "na_pass": True}),
        ]
        assert result.warnings == []

    def test_json_schema_boolean_and_nullable_properties(self):
        schema = {
            "type": "object",
            "required": ["any", "maybe", "opt", "never"],
            "properties": {
                "any": True,
                "never": False,
                "maybe": {"type": ["string", "null"]},
                "opt": {"anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]},
            },
        }

        methods, result = _import_methods(schema, "json_schema")

        assert result.columns == [
            ("any", None),
            ("never", None),
            ("maybe", "String"),
            ("opt", "Int64"),
        ]
        # A property that may be null isn't made not-null by `required`
        assert methods == [
            ("col_vals_not_null", {"columns": "any"}),
            ("col_vals_not_null", {"columns": "never"}),
            ("col_vals_ge", {"columns": "opt", "value": 0, "na_pass": True}),
        ]
        assert any("'never'" in w for w in result.warnings)

    @pytest.mark.parametrize(
        "json_type, dtype",
        [
            (["string"], "String"),
            (["null", "integer"], "Int64"),
            (["integer", "number"], ["Int64", "Float64"]),
            (["number", "integer", "null"], ["Float64", "Int64"]),
            (["string", "string"], "String"),
            (["null"], None),
            ([], None),
            (["array", "null"], None),
        ],
    )
    def test_json_schema_type_lists(self, json_type, dtype):
        schema = {"type": "object", "properties": {"x": {"type": json_type}}}
        _, result = _import_methods(schema, "json_schema")
        assert result.columns == [("x", dtype)]
        assert result.warnings == []

    @pytest.mark.parametrize("json_type", [["integer", "string"], ["string", "null", "integer"]])
    def test_json_schema_several_types(self, json_type):
        schema = {
            "type": "object",
            "required": ["code"],
            "properties": {
                "id": {"type": "integer"},
                "code": {"type": json_type, "enum": [7, "A1"]},
            },
        }
        methods, result = _import_methods(schema, "json_schema")
        dtypes = ["String", "Int64"] if json_type[0] == "string" else ["Int64", "String"]
        assert result.columns == [("id", "Int64"), ("code", dtypes)]
        assert result.warnings == []
        assert ("col_vals_not_null" in [method for method, _ in methods]) is (
            "null" not in json_type
        )

        # A column of either type has the right schema, and one of another type doesn't
        for values, passed in (([7, 7], True), (["A1", "A1"], True), ([7.5, 7.5], False)):
            validation = result.to_validate(
                pl.DataFrame({"id": [1, 2], "code": values})
            ).interrogate()
            step = validation.validation_info[0]
            assert step.assertion_type == "col_schema_match"
            assert step.all_passed is passed

    def test_json_schema_integer_or_number_takes_either_column(self):
        # (an integer is also a number, so a column of either dtype matches the schema)
        schema = {"type": "object", "properties": {"x": {"type": ["integer", "number"]}}}
        _, result = _import_methods(schema, "json_schema")

        for values in ([1, 2], [1.5, 2.0]):
            validation = result.to_validate(pl.DataFrame({"x": values})).interrogate()
            assert validation.all_passed()

    def test_json_schema_type_with_no_dtype_is_a_warning(self):
        schema = {"type": "object", "properties": {"x": {"type": ["array", "string"]}}}
        _, result = _import_methods(schema, "json_schema")

        assert result.columns == [("x", None)]
        assert result.warnings == [
            "Column 'x': JSON Schema type ['array', 'string'] allows a type with no Pointblank "
            "dtype, so the type of the column isn't checked."
        ]
        assert result.coverage < 1.0

    def test_json_schema_type_list_round_trips(self):
        schema = {"type": "object", "properties": {"x": {"type": ["integer", "number"]}}}
        _, result = _import_methods(schema, "json_schema")

        exported = export_contract(result.to_contract(), format="json_schema")
        assert exported["properties"]["x"] == {"type": ["integer", "number"]}

    def test_unread_keywords_are_warnings(self):
        schema = {
            "type": "object",
            "properties": {"n": {"type": "number", "multipleOf": 5, "description": "a number"}},
        }
        _, result = _import_methods(schema, "json_schema")
        assert result.warnings == [
            "Column 'n': JSON Schema keyword 'multipleOf' has no Pointblank equivalent — skipped."
        ]
        assert result.coverage < 1.0

        frictionless = {"fields": [{"name": "s", "type": "list", "constraints": {"maxLength": 9}}]}
        _, result = _import_methods(frictionless, "frictionless")
        assert any("'maxLength'" in w for w in result.warnings)
        assert result.coverage < 1.0

    @pytest.mark.parametrize(
        "fmt, source",
        [
            (
                "json_schema",
                {
                    "type": "object",
                    "properties": {
                        "s": {"type": ["string", "null"], "minLength": 2, "maxLength": 3}
                    },
                },
            ),
            (
                "json_schema",
                {"$schema": "x", "properties": {"s": {"minLength": 2, "maxLength": 3}}},
            ),
            (
                "frictionless",
                {
                    "fields": [
                        {
                            "name": "s",
                            "type": "string",
                            "constraints": {"minLength": 2, "maxLength": 3.0},
                        }
                    ]
                },
            ),
            (
                "odcs",
                {
                    "schema": [
                        {
                            "name": "t",
                            "properties": [
                                {
                                    "name": "s",
                                    "logicalType": "string",
                                    "logicalTypeOptions": {"minLength": 2, "maxLength": 3},
                                }
                            ],
                        }
                    ]
                },
            ),
            (
                "odcs",
                {
                    "dataset": [
                        {
                            "table": "t",
                            "columns": [
                                {
                                    "column": "s",
                                    "logicalType": "string",
                                    "minLength": 2,
                                    "maxLength": 3,
                                }
                            ],
                        }
                    ]
                },
            ),
        ],
    )
    def test_string_lengths(self, fmt, source):
        methods, result = _import_methods(source, fmt)
        assert methods == [
            ("col_vals_str_len", {"columns": "s", "min_val": 2, "na_pass": True}),
            ("col_vals_str_len", {"columns": "s", "max_val": 3, "na_pass": True}),
        ]
        assert result.warnings == []
        assert result.coverage == 1.0

        tbl = pl.DataFrame({"s": ["a", "ab", "abc", "abcd", None]})
        validation = result.to_validate(tbl).interrogate()
        lengths = [
            v.n_passed for v in validation.validation_info if v.assertion_type == "col_vals_str_len"
        ]
        assert lengths == [4, 4]

        # The lengths are the same after an export
        exported = export_contract(result.to_contract("t"), format=fmt)
        assert _import_methods(exported, fmt)[0] == methods

    @pytest.mark.parametrize(
        "prop",
        [
            {"type": "integer", "minLength": 2},
            {"type": "array", "minLength": 2},
            {"type": "string", "minLength": -1},
            {"type": "string", "minLength": 1.5},
            {"type": "string", "minLength": True},
            {"type": "string", "minLength": "2"},
        ],
    )
    def test_lengths_that_arent_of_a_string_are_warnings(self, prop):
        schema = {"type": "object", "properties": {"s": prop}}
        methods, result = _import_methods(schema, "json_schema")
        assert methods == []
        assert len(result.warnings) == 1

        schema = {"schema": [{"name": "t", "properties": [{"name": "s"}]}]}
        schema["schema"][0]["properties"][0] |= {
            "logicalType": prop["type"],
            "logicalTypeOptions": {"minLength": prop["minLength"]},
        }
        methods, result = _import_methods(schema, "odcs")
        assert methods == []
        assert len(result.warnings) == 1

    def test_frictionless_exclusive_bounds_and_primary_key(self):
        schema = {
            "fields": [
                {
                    "name": "id",
                    "type": "integer",
                    "constraints": {"required": True, "exclusiveMinimum": 0},
                },
                {"name": "x", "type": "number", "constraints": {"exclusiveMaximum": 1.5}},
            ],
            "primaryKey": ["id"],
        }

        methods, result = _import_methods(schema, "frictionless")

        # `required` and the primary key give one not-null check, not two
        assert methods.count(("col_vals_not_null", {"columns": "id"})) == 1
        assert ("col_vals_gt", {"columns": "id", "value": 0, "na_pass": True}) in methods
        assert ("col_vals_lt", {"columns": "x", "value": 1.5, "na_pass": True}) in methods
        assert result.warnings == []

    def test_dbt_arguments_and_where(self):
        schema = {
            "version": 2,
            "models": [
                {
                    "name": "m",
                    "columns": [
                        {
                            "name": "status",
                            "data_tests": [
                                {"accepted_values": {"arguments": {"values": ["a", "b"]}}},
                                {
                                    "not_null": {"config": {"where": "status_date > '2020-01-01'"}},
                                },
                                {"unique": {"where": "is_current"}},
                                {
                                    "relationships": {
                                        "arguments": {"to": "ref('other')", "field": "id"}
                                    }
                                },
                            ],
                        }
                    ],
                    "data_tests": [
                        {
                            "dbt_utils.unique_combination_of_columns": {
                                "arguments": {"combination_of_columns": ["a", "b"]}
                            }
                        },
                        {
                            "dbt_utils.unique_combination_of_columns": {
                                "combination_of_columns": ["c", "d"],
                                "config": {"where": "c > 0"},
                            }
                        },
                    ],
                }
            ],
        }

        methods, result = _import_methods(schema, "dbt")

        assert methods == [
            ("col_vals_in_set", {"columns": "status", "set": ["a", "b", None]}),
            ("rows_distinct", {"columns_subset": ["a", "b"]}),
        ]
        assert sum("`where` condition" in w for w in result.warnings) == 3
        assert any("ref('other').id" in w for w in result.warnings)

    def test_odcs_v3(self):
        doc = {
            "apiVersion": "v3.0.2",
            "kind": "DataContract",
            "id": "c1",
            "name": "Orders contract",
            "version": "1.0.0",
            "status": "active",
            "description": {"purpose": "Orders placed online"},
            "schema": [
                {"name": "customers", "properties": [{"name": "c", "logicalType": "string"}]},
                {
                    "name": "orders",
                    "physicalName": "tbl_orders",
                    "logicalType": "object",
                    "properties": [
                        {
                            "name": "line",
                            "logicalType": "integer",
                            "physicalType": "bigint",
                            "primaryKey": True,
                            "primaryKeyPosition": 2,
                        },
                        {
                            "name": "order_id",
                            "logicalType": "string",
                            "primaryKey": True,
                            "primaryKeyPosition": 1,
                            "logicalTypeOptions": {"pattern": "^O-", "multipleOf": 9},
                        },
                        {
                            "name": "amount",
                            "logicalType": "number",
                            "required": True,
                            "logicalTypeOptions": {"minimum": 0, "exclusiveMinimum": True},
                        },
                        {
                            "name": "qty",
                            "logicalType": "integer",
                            "logicalTypeOptions": {"exclusiveMaximum": 100},
                        },
                        {
                            "name": "status",
                            "logicalType": "string",
                            "unique": True,
                            "quality": [
                                {"type": "library", "rule": "validValues", "validValues": ["a"]},
                                {"rule": "nullCheck", "mustBe": 0},
                                {"rule": "duplicateCount", "mustBeGreaterThan": 5},
                                {"type": "sql", "query": "SELECT 1", "mustBe": 0},
                            ],
                        },
                        {"name": "placed", "logicalType": "date"},
                        {"name": "items", "logicalType": "array"},
                    ],
                    "quality": [{"rule": "duplicateCount", "mustBe": 0}, {"rule": "rowCount"}],
                },
            ],
        }

        methods, result = _import_methods(doc, "odcs", table="tbl_orders")

        assert result.metadata == {
            "title": "Orders contract",
            "description": "Orders placed online",
        }
        assert result.columns == [
            ("line", "Int64"),
            ("order_id", "String"),
            ("amount", "Float64"),
            ("qty", "Int64"),
            ("status", "String"),
            ("placed", "Date"),
            ("items", None),
        ]
        assert methods == [
            ("col_vals_regex", {"columns": "order_id", "pattern": "^O-", "na_pass": True}),
            ("col_vals_not_null", {"columns": "amount"}),
            ("col_vals_gt", {"columns": "amount", "value": 0, "na_pass": True}),
            ("col_vals_lt", {"columns": "qty", "value": 100, "na_pass": True}),
            ("rows_distinct", {"columns_subset": "status"}),
            ("col_vals_in_set", {"columns": "status", "set": ["a", None]}),
            ("col_vals_not_null", {"columns": "status"}),
            # The primary key, with its columns in the order of their positions
            ("col_vals_not_null", {"columns": "order_id"}),
            ("col_vals_not_null", {"columns": "line"}),
            ("rows_distinct", {"columns_subset": ["order_id", "line"]}),
            ("rows_distinct", {}),
        ]
        assert len(result.warnings) == 4
        assert result.coverage < 1.0

        # The first table, by default
        _, result = _import_methods(doc, "odcs")
        assert result.columns == [("c", "String")]

    def test_odcs_v2_composite_primary_key(self):
        doc = {
            "kind": "DataContract",
            "apiVersion": "v2.2.2",
            "dataset": [
                {
                    "table": "t",
                    "columns": [
                        {"column": "a", "isPrimaryKey": True, "isNullable": False},
                        {"column": "b", "isPrimaryKey": True},
                    ],
                }
            ],
        }

        methods, _ = _import_methods(doc, "odcs")

        assert methods == [
            ("col_vals_not_null", {"columns": "a"}),
            ("col_vals_not_null", {"columns": "b"}),
            ("rows_distinct", {"columns_subset": ["a", "b"]}),
        ]

    def test_to_validate_and_to_python_with_any_column_names(self):
        schema = {
            "type": "object",
            "properties": {
                "first name": {"type": "string"},
                "class": {"type": "integer"},
                "tbl": {"type": "integer"},
                # A column of any type
                "x": {"enum": [1]},
            },
        }
        data = pl.DataFrame({"first name": ["a"], "class": [1], "tbl": [2], "x": [1]})
        result = import_contract(schema, format="json_schema")

        assert result.to_validate(data).interrogate().all_passed()
        assert result.to_contract().validate(data).all_passed()

        namespace = {"data": data}
        exec(result.to_python(), namespace)
        assert namespace["validation"].interrogate().all_passed()

    def test_to_validate_warns_once(self):
        from pointblank.adapters._base import ContractImport, MappedConstraint

        result = ContractImport(
            source_format="x",
            source_path=None,
            source_version=None,
            columns=[("a", None)],
            constraints=[MappedConstraint(method="nope", kwargs={}, source_description="")],
            metadata={},
            warnings=[],
            coverage=1.0,
        )
        data = pl.DataFrame({"a": [1]})
        result.to_validate(data)
        result.to_validate(data)

        assert result.warnings == ["Validate has no method 'nope' — skipped."]
