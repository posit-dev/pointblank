from __future__ import annotations

import base64
import re

import pytest

import pointblank as pb
from pointblank._utils import _arrow_without_extension_types, _nested_columns_as_text

pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")
nw = pytest.importorskip("narwhals")

# Bytes that aren't valid UTF-8, plain ASCII bytes, a null, and a zero byte
VALUES = [b"\x01\x02\xff\xfe", b"abc", None, b"\x00\x80"]
HEX = ["0102fffe", "616263", None, "0080"]


def _tables():
    return {
        "polars": pl.DataFrame({"id": [1, 2, 3, 4], "b": VALUES}),
        "polars-lazy": pl.LazyFrame({"id": [1, 2, 3, 4], "b": VALUES}),
        "pandas": pd.DataFrame({"id": [1, 2, 3, 4], "b": VALUES}),
        # (columns of PyArrow types, as `dtype_backend="pyarrow"` gives)
        "pandas-arrow": pd.DataFrame(
            {"id": [1, 2, 3, 4], "b": pd.array(VALUES, dtype=pd.ArrowDtype(pa.binary()))}
        ),
        "pandas-arrow-large": pd.DataFrame(
            {"id": [1, 2, 3, 4], "b": pd.array(VALUES, dtype=pd.ArrowDtype(pa.large_binary()))}
        ),
        "pyarrow": pa.table({"id": [1, 2, 3, 4], "b": pa.array(VALUES, pa.binary())}),
    }


def _cells(html: str) -> list[str]:
    return [re.sub(r"<[^>]+>", "", cell) for cell in re.findall(r"<td[^>]*>(.*?)</td>", html, re.S)]


def _csv_downloads(html: str) -> list[str]:
    return [
        base64.b64decode(encoded).decode("utf-8")
        for encoded in re.findall(r'data:text/csv;base64,([^"]+)"', html)
    ]


class _Wkb(pa.ExtensionType):
    # An extension type with binary storage, as GeoParquet's `geoarrow.wkb` is
    def __init__(self):
        super().__init__(pa.binary(), "pointblank.test_wkb")

    def __arrow_ext_serialize__(self):
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        return cls()


def _extension_table():
    storage = pa.array(VALUES, pa.binary())
    return pa.table({"id": [1, 2, 3, 4], "b": pa.ExtensionArray.from_storage(_Wkb(), storage)})


def _extension_metadata_table():
    # A table read from a GeoParquet file has this field metadata when the extension type isn't
    # registered with PyArrow
    field = pa.field("b", pa.binary(), metadata={b"ARROW:extension:name": b"geoarrow.wkb"})
    schema = pa.schema([pa.field("id", pa.int64()), field])
    return pa.table({"id": [1, 2, 3, 4], "b": pa.array(VALUES, pa.binary())}, schema=schema)


@pytest.mark.parametrize(
    "backend", ["polars", "pandas", "pandas-arrow", "pandas-arrow-large", "pyarrow"]
)
def test_binary_columns_as_text(backend):
    tbl = _tables()[backend]

    text = nw.from_native(_nested_columns_as_text(nw.from_native(tbl)).to_native())

    assert text["id"].to_list() == [1, 2, 3, 4]
    assert [
        None if value is None or value != value else value for value in text["b"].to_list()
    ] == HEX


def test_extension_columns_as_text():
    if int(pl.__version__.split(".")[0]) < 2:
        pytest.skip("Polars before 2.0 can't read extension types")

    frame = nw.from_native(pl.from_arrow(_extension_table()))

    assert _nested_columns_as_text(frame).to_native()["b"].to_list() == HEX


@pytest.mark.parametrize("backend", list(_tables()))
def test_preview_with_binary_column(backend):
    html = pb.preview(_tables()[backend]).as_raw_html()

    cells = _cells(html)
    assert "0102fffe" in cells and "616263" in cells


@pytest.mark.parametrize("backend", list(_tables()))
def test_reports_with_binary_column(backend):
    validation = (
        pb.Validate(data=_tables()[backend]).col_vals_gt(columns="id", value=2).interrogate()
    )

    # The rows that failed are in the report's CSV download, with the bytes as hex
    (csv_text,) = _csv_downloads(validation.get_tabular_report().as_raw_html())
    assert "0102fffe" in csv_text and "616263" in csv_text

    assert "0102fffe" in _cells(validation.get_step_report(i=1).as_raw_html())


@pytest.mark.parametrize("make_tbl", [_extension_table, _extension_metadata_table])
def test_pyarrow_table_with_extension_type(make_tbl):
    tbl = make_tbl()

    assert "0102fffe" in _cells(pb.preview(tbl).as_raw_html())
    pb.missing_vals_tbl(tbl).as_raw_html()

    validation = (
        pb.Validate(data=tbl)
        .col_vals_gt(columns="id", value=2)
        .col_vals_sql("id > 1")
        .interrogate()
    )
    assert [step.n_passed for step in validation.validation_info] == [2, 3]
    assert "0102fffe" in _cells(validation.get_step_report(i=1).as_raw_html())


@pytest.mark.parametrize("make_tbl", [_extension_table, _extension_metadata_table])
def test_arrow_without_extension_types(make_tbl):
    tbl = make_tbl()

    storage = _arrow_without_extension_types(tbl)

    assert storage.schema.field("b").type == pa.binary()
    assert not storage.schema.field("b").metadata
    assert storage.column("b").to_pylist() == VALUES
    assert pl.from_arrow(storage)["b"].to_list() == VALUES


def test_arrow_without_extension_types_keeps_other_tables():
    tbl = _tables()["pyarrow"]

    assert _arrow_without_extension_types(tbl) is tbl


@pytest.mark.parametrize(
    "make_tbl",
    [
        pytest.param(lambda: _tables()[backend], id=backend)
        for backend in ["polars", "polars-lazy", "pandas", "pyarrow"]
    ]
    + [_extension_table, _extension_metadata_table],
)
def test_rows_distinct_extract_with_binary_column(make_tbl):
    # The duplicate rows are found by their bytes, which aren't valid UTF-8 text
    tbl = nw.concat([nw.from_native(make_tbl())] * 2).to_native()

    validation = (
        pb.Validate(data=tbl).rows_distinct().rows_distinct(columns_subset=["b"]).interrogate()
    )

    for i in (1, 2):
        step = validation.validation_info[i - 1]
        assert (step.n_passed, step.n_failed) == (0, 8)
        assert "extract_error" not in (step.notes or {})
        extract = nw.from_native(validation.get_data_extracts(i=i, frame=True))
        assert extract["_row_num_"].to_list() == [1, 5, 2, 6, 3, 7, 4, 8]
        assert extract["b"].to_list() == [value for value in VALUES for _ in range(2)]
