import pytest

import pointblank as pb


def _reserved_names_meta() -> pb.MetadataImport:
    return pb.MetadataImport(
        source_format="frictionless",
        variables=[
            pb.VariableMetadata(name="columns", dtype="Int64"),
            pb.VariableMetadata(name="tbl", dtype="String"),
            pb.VariableMetadata(name="self", dtype="Float64"),
            pb.VariableMetadata(name="a", dtype="Int64"),
            pb.VariableMetadata(name="a", dtype="String"),
        ],
    )


def test_to_schema_handles_reserved_names_and_duplicates():
    schema = _reserved_names_meta().to_schema()
    assert schema.columns == [
        ("columns", "Int64"),
        ("tbl", "String"),
        ("self", "Float64"),
        ("a", "String"),
    ]


def test_to_validate_handles_reserved_names_and_duplicates():
    pl = pytest.importorskip("polars")

    df = pl.DataFrame({"columns": [1, 2], "tbl": ["x", "y"], "self": [1.5, 2.5], "a": ["p", "q"]})
    assert _reserved_names_meta().to_validate(df).interrogate().all_passed()


def test_to_schema_empty_variables_still_raises():
    meta = pb.MetadataImport(source_format="frictionless", variables=[])
    with pytest.raises(ValueError, match="Either `columns`, `tbl`"):
        meta.to_schema()
