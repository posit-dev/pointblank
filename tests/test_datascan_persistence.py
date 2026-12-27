import datetime
import decimal
import json
import sqlite3

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import pointblank as pb
from pointblank.datascan import (
    DataScan,
    DataScanDiff,
    _extract_categorical_freqs,
    _same_stat,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_df():
    return pl.DataFrame(
        {
            "id": [1, 2, 3, None],
            "name": ["Alice", "Bob", "Charlie", "Diana"],
            "score": [95.5, 82.3, None, 91.0],
            "active": [True, False, True, True],
        }
    )


@pytest.fixture
def scan(sample_df):
    return DataScan(data=sample_df, tbl_name="test_table")


# ── to_dict ───────────────────────────────────────────────────────────────────


def test_to_dict_structure(scan):
    d = scan.to_dict()
    assert "metadata" in d
    assert "columns" in d
    assert d["metadata"]["table_name"] == "test_table"
    assert d["metadata"]["row_count"] == 4
    assert d["metadata"]["columns"] == ["id", "name", "score", "active"]
    assert len(d["columns"]) == 4


def test_to_dict_column_entries(scan):
    d = scan.to_dict()
    col_entry = d["columns"][0]
    assert "colname" in col_entry
    assert "coltype" in col_entry
    assert "sample_data" in col_entry
    assert "statistics" in col_entry
    assert isinstance(col_entry["statistics"], dict)


def test_to_dict_no_svg_icons(scan):
    d = scan.to_dict()
    json_str = json.dumps(d, default=str)
    assert "<svg" not in json_str


def test_to_dict_statistics_present(scan):
    d = scan.to_dict()
    id_col = next(c for c in d["columns"] if c["colname"] == "id")
    stats = id_col["statistics"]
    assert "n_missing" in stats
    assert "n_unique" in stats
    assert "mean" in stats


# ── from_dict round-trip ──────────────────────────────────────────────────────


def test_from_dict_round_trip(scan):
    d = scan.to_dict()
    restored = DataScan.from_dict(d)

    assert restored.tbl_name == scan.tbl_name
    assert restored.profile.row_count == scan.profile.row_count
    assert restored.profile.columns == scan.profile.columns
    assert len(restored.profile.column_profiles) == len(scan.profile.column_profiles)


def test_from_dict_preserves_stats(scan):
    d = scan.to_dict()
    restored = DataScan.from_dict(d)

    for orig, rest in zip(scan.profile.column_profiles, restored.profile.column_profiles):
        orig_stats = {s.name: s.val for s in orig.statistics}
        rest_stats = {s.name: s.val for s in rest.statistics}
        assert orig_stats == rest_stats, f"Stats mismatch for column {orig.colname}"


def test_from_dict_preserves_sample_data(scan):
    d = scan.to_dict()
    restored = DataScan.from_dict(d)

    for orig, rest in zip(scan.profile.column_profiles, restored.profile.column_profiles):
        assert list(orig.sample_data) == list(rest.sample_data)


def test_from_dict_no_original_data(scan):
    d = scan.to_dict()
    restored = DataScan.from_dict(d)
    assert restored.nw_data is None


# ── to_json / from_json ──────────────────────────────────────────────────────


def test_json_round_trip(scan):
    json_str = scan.to_json()
    restored = DataScan.from_json(json_str)

    assert restored.tbl_name == scan.tbl_name
    assert restored.profile.row_count == scan.profile.row_count
    assert len(restored.profile.column_profiles) == len(scan.profile.column_profiles)


def test_to_json_is_valid_json(scan):
    json_str = scan.to_json()
    parsed = json.loads(json_str)
    assert isinstance(parsed, dict)
    assert "metadata" in parsed
    assert "columns" in parsed


# ── save_to_json / load_from_json ─────────────────────────────────────────────


def test_file_round_trip(scan, tmp_path):
    filepath = str(tmp_path / "scan.json")
    scan.save_to_json(filepath)

    loaded = DataScan.load_from_json(filepath)
    assert loaded.tbl_name == scan.tbl_name
    assert loaded.profile.row_count == scan.profile.row_count

    for orig, rest in zip(scan.profile.column_profiles, loaded.profile.column_profiles):
        orig_stats = {s.name: s.val for s in orig.statistics}
        rest_stats = {s.name: s.val for s in rest.statistics}
        assert orig_stats == rest_stats


def test_saved_file_is_readable_json(scan, tmp_path):
    filepath = str(tmp_path / "scan.json")
    scan.save_to_json(filepath)

    with open(filepath) as f:
        content = f.read()
    parsed = json.loads(content)
    assert parsed["metadata"]["table_name"] == "test_table"


# ── Pandas input ──────────────────────────────────────────────────────────────


def test_pandas_round_trip():
    df = pd.DataFrame(
        {
            "x": [1, 2, 3],
            "y": ["a", "b", "c"],
        }
    )
    scan = DataScan(data=df, tbl_name="pandas_test")
    d = scan.to_dict()
    restored = DataScan.from_dict(d)

    assert restored.profile.row_count == 3
    assert len(restored.profile.column_profiles) == 2


# ── compare: no changes ──────────────────────────────────────────────────────


def test_compare_identical(scan):
    diff = scan.compare(scan)
    assert not diff.has_changes
    assert diff.columns_added == []
    assert diff.columns_removed == []
    assert diff.columns_type_changed == []
    assert diff.row_count_diff == (4, 4)


def test_compare_identical_loaded(scan):
    restored = DataScan.from_dict(scan.to_dict())
    diff = scan.compare(restored)
    assert not diff.has_changes


def _temporal_and_decimal_table(backend, tmp_path, shift=0):
    """A table whose dates, datetimes, times and Decimals are all later or larger by `shift`."""
    df = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, day + shift) for day in (1, 9)],
            "datetime": [datetime.datetime(2024, 1, day + shift, 5, 0, 0, 120) for day in (1, 9)],
            "time": [datetime.time(hour + shift, 30) for hour in (1, 9)],
            "decimal": [decimal.Decimal(f"{number + shift}.10") for number in (1, 9)],
            "float": [1.0, float("inf")],
        }
    )
    if backend == "polars":
        return df
    if backend == "pandas":
        return df.to_pandas()
    if backend == "pyarrow":
        return df.to_arrow()

    ibis = pytest.importorskip("ibis")
    if backend == "duckdb":
        return ibis.duckdb.connect().create_table("tbl", df.to_arrow())

    path = tmp_path / f"tbl_{shift}.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE tbl (date DATE, datetime TIMESTAMP, float REAL)")
    rows = df.select(pl.col("date", "datetime").cast(pl.String), "float").rows()
    con.executemany("INSERT INTO tbl VALUES (?, ?, ?)", rows)
    con.commit()
    con.close()
    return ibis.sqlite.connect(path).table("tbl")


@pytest.mark.parametrize(
    "backend, bound_columns",
    [
        ("polars", {"date", "datetime", "time", "decimal"}),
        # (pandas has times and Decimals as `object` columns, which aren't profiled)
        ("pandas", {"date", "datetime"}),
        ("pyarrow", {"date", "datetime", "time", "decimal"}),
        ("duckdb", {"date", "datetime", "time", "decimal"}),
        ("sqlite", {"date", "datetime"}),
    ],
)
def test_compare_with_scan_loaded_from_json(backend, bound_columns, tmp_path):
    scan = DataScan(_temporal_and_decimal_table(backend, tmp_path))
    restored = DataScan.from_json(scan.to_json())
    assert {p.colname for p in scan.profile.column_profiles} == bound_columns | {"float"}

    # JSON has the bounds as text, which isn't a change
    assert not scan.compare(restored).has_changes
    assert not restored.compare(scan).has_changes

    # A real change is still found, whichever of the scans was loaded
    later = DataScan(_temporal_and_decimal_table(backend, tmp_path, shift=1))
    for diff in (later.compare(restored), restored.compare(later)):
        changed = {c.colname: set(c.stat_diffs) for c in diff.column_diffs if c.stat_diffs}
        assert set(changed) == bound_columns
        assert all({"min", "max"} <= stats for stats in changed.values())


@pytest.mark.parametrize("values", [[datetime.date(2024, 1, 1)] * 2, [1] * 2])
def test_compare_text_column_with_same_looking_values_loaded_from_json(values):
    scan = DataScan(pl.DataFrame({"x": values}))
    text_scan = DataScan(pl.DataFrame({"x": [str(value) for value in values]}))
    for live, saved in ((scan, text_scan), (text_scan, scan)):
        restored = DataScan.from_json(saved.to_json())
        for diff in (live.compare(restored), restored.compare(live)):
            assert diff.has_changes
            assert diff.columns_type_changed == ["x"]


def test_compare_nan_stat_of_string_column_loaded_from_json():
    # pandas gives NaN for the SD of one string's length, and it stays text when loaded
    scan = DataScan(pd.DataFrame({"x": ["a"]}))
    restored = DataScan.from_json(scan.to_json())
    assert not scan.compare(restored).has_changes
    assert not restored.compare(scan).has_changes


@pytest.mark.parametrize(
    "text, value",
    [
        ("1", 1),
        ("1.5", 1.5),
        ("True", True),
        ("None", None),
        ("NaN", float("inf")),
        ("Infinity", float("-inf")),
        ("2024-01-02", datetime.date(2024, 1, 1)),
        ("2024-01-01", datetime.datetime(2024, 1, 1)),
        ("1.11", decimal.Decimal("1.10")),
        ("a", "b"),
    ],
)
def test_same_stat_keeps_text_apart_from_other_values(text, value):
    assert not _same_stat(text, value)
    assert not _same_stat(value, text)


_BOOL_TABLES = {
    "polars": lambda values: pl.DataFrame({"flag": pl.Series(values, dtype=pl.Boolean)}),
    "pyarrow": lambda values: pa.table({"flag": pa.array(values, type=pa.bool_())}),
    "pandas-boolean": lambda values: pd.DataFrame({"flag": pd.array(values, dtype="boolean")}),
    "pandas-object": lambda values: pd.DataFrame({"flag": pd.Series(values, dtype="object")}),
}

_RELOADS = {
    "json": lambda scan: DataScan.from_json(scan.to_json()),
    "dict": lambda scan: DataScan.from_dict(scan.to_dict()),
}


@pytest.mark.parametrize("reload", _RELOADS.values(), ids=_RELOADS.keys())
@pytest.mark.parametrize("table", _BOOL_TABLES.values(), ids=_BOOL_TABLES.keys())
@pytest.mark.parametrize(
    "values", [[True, False, True, None], [None, None, None]], ids=["some-missing", "all-missing"]
)
def test_compare_unchanged_bool_column_with_reloaded_scan(values, table, reload):
    live = DataScan(table(values))
    reloaded = reload(live)

    for diff in (live.compare(reloaded), reloaded.compare(live)):
        assert not diff.has_changes
        assert all(d.drift_scores == {} for d in diff.column_diffs)


@pytest.mark.parametrize("reload", _RELOADS.values(), ids=_RELOADS.keys())
@pytest.mark.parametrize("backend", ["polars", "pyarrow", "pandas-boolean"])
def test_compare_changed_bool_column_with_reloaded_scan(backend, reload):
    table = _BOOL_TABLES[backend]
    base = DataScan(table([True, True, True, False, None]))
    cur = DataScan(table([True, False, False, False, None]))
    expected = cur.compare(base).column_diffs[0].drift_scores
    assert expected["psi"] > 0

    # The drift is the same as between the two live scans
    for diff in (
        cur.compare(reload(base)),
        reload(cur).compare(base),
        reload(cur).compare(reload(base)),
    ):
        assert diff.has_changes
        assert diff.column_diffs[0].drift_scores == expected


def test_compare_missing_count_of_bool_column_with_reloaded_scan():
    base = DataScan(pl.DataFrame({"flag": [True, False, None]}))
    cur = DataScan(pl.DataFrame({"flag": [True, False, None, None]}))

    diff = cur.compare(DataScan.from_json(base.to_json()))
    column = diff.column_diffs[0]
    assert diff.has_changes
    assert column.stat_diffs["n_missing"] == (1, 2)
    # The shares of `True` and `False` among the values that aren't missing are the same
    assert column.drift_scores == {}


@pytest.mark.parametrize("coltype", ["String", "geometry"])
def test_saved_freqs_of_other_columns_are_kept(coltype):
    freqs = {"None": 2, "<NA>": 1, "Point": 3}
    entry = {"colname": "x", "coltype": coltype, "statistics": {"freqs": freqs}}
    restored = DataScan.from_dict(
        {"metadata": {"row_count": 6, "columns": ["x"]}, "columns": [entry]}
    )

    assert _extract_categorical_freqs(restored, "x") == freqs


def test_missing_looking_text_of_string_column_is_counted():
    scan = DataScan(pl.DataFrame({"x": ["None", "<NA>", "None", None]}))

    assert _extract_categorical_freqs(scan, "x") == {"None": 2, "<NA>": 1}


# ── compare: schema drift ────────────────────────────────────────────────────


def test_compare_column_added():
    base = DataScan(data=pl.DataFrame({"a": [1, 2]}))
    cur = DataScan(data=pl.DataFrame({"a": [1, 2], "b": [3, 4]}))

    diff = cur.compare(base)
    assert diff.columns_added == ["b"]
    assert diff.columns_removed == []
    assert diff.has_changes


def test_compare_column_removed():
    base = DataScan(data=pl.DataFrame({"a": [1, 2], "b": [3, 4]}))
    cur = DataScan(data=pl.DataFrame({"a": [1, 2]}))

    diff = cur.compare(base)
    assert diff.columns_added == []
    assert diff.columns_removed == ["b"]
    assert diff.has_changes


def test_compare_column_type_changed():
    base = DataScan(data=pl.DataFrame({"a": [1, 2, 3]}))
    cur = DataScan(data=pl.DataFrame({"a": ["x", "y", "z"]}))

    diff = cur.compare(base)
    assert diff.columns_type_changed == ["a"]
    assert diff.has_changes


# ── compare: statistical drift ───────────────────────────────────────────────


def test_compare_stat_changes():
    base = DataScan(data=pl.DataFrame({"x": [1, 2, 3]}))
    cur = DataScan(data=pl.DataFrame({"x": [10, 20, 30]}))

    diff = cur.compare(base)
    assert diff.has_changes

    x_diff = next(d for d in diff.column_diffs if d.colname == "x")
    assert "mean" in x_diff.stat_diffs
    baseline_mean, current_mean = x_diff.stat_diffs["mean"]
    assert baseline_mean == 2.0
    assert current_mean == 20.0


def test_compare_null_rate_change():
    base = DataScan(data=pl.DataFrame({"x": [1, 2, 3]}))
    cur = DataScan(data=pl.DataFrame({"x": [1, None, None]}))

    diff = cur.compare(base)
    x_diff = next(d for d in diff.column_diffs if d.colname == "x")
    assert "n_missing" in x_diff.stat_diffs
    assert x_diff.stat_diffs["n_missing"] == (0, 2)


def test_compare_row_count_diff():
    base = DataScan(data=pl.DataFrame({"x": [1, 2, 3]}))
    cur = DataScan(data=pl.DataFrame({"x": [1, 2, 3, 4, 5]}))

    diff = cur.compare(base)
    assert diff.row_count_diff == (3, 5)


# ── compare: to_dict ─────────────────────────────────────────────────────────


def test_compare_to_dict():
    base = DataScan(data=pl.DataFrame({"a": [1, 2], "b": [3, 4]}))
    cur = DataScan(data=pl.DataFrame({"a": [10, 20], "c": [5, 6]}))

    diff = cur.compare(base)
    d = diff.to_dict()

    assert "row_count" in d
    assert "columns_added" in d
    assert "columns_removed" in d
    assert "stat_diffs" in d
    assert "c" in d["columns_added"]
    assert "b" in d["columns_removed"]
    assert "a" in d["stat_diffs"]


# ── compare: tabular report ──────────────────────────────────────────────────


def test_compare_tabular_report():
    from great_tables import GT

    base = DataScan(data=pl.DataFrame({"a": [1, 2], "b": [3, 4]}), tbl_name="v1")
    cur = DataScan(data=pl.DataFrame({"a": [10, 20], "c": [5, 6]}), tbl_name="v2")

    diff = cur.compare(base)
    report = diff.get_tabular_report()
    assert isinstance(report, GT)


def test_compare_tabular_report_no_changes(scan):
    diff = scan.compare(scan)
    report = diff.get_tabular_report()
    assert isinstance(report, type(report))


# ── compare: repr ─────────────────────────────────────────────────────────────


def test_compare_repr():
    base = DataScan(data=pl.DataFrame({"a": [1, 2], "b": [3, 4]}))
    cur = DataScan(data=pl.DataFrame({"a": [10, 20], "c": [5, 6]}))

    diff = cur.compare(base)
    r = repr(diff)
    assert "DataScanDiff" in r
    assert "added=1" in r
    assert "removed=1" in r


# ── Edge cases ────────────────────────────────────────────────────────────────


def test_from_dict_missing_table_name():
    d = {
        "metadata": {"row_count": 0, "columns": []},
        "columns": [],
    }
    restored = DataScan.from_dict(d)
    assert restored.tbl_name is None


def test_compare_both_empty():
    base = DataScan(data=pl.DataFrame({"a": pl.Series([], dtype=pl.Int64)}))
    cur = DataScan(data=pl.DataFrame({"a": pl.Series([], dtype=pl.Int64)}))

    diff = cur.compare(base)
    assert not diff.has_changes


def test_from_dict_preserves_bool_freqs():
    df = pl.DataFrame({"flag": [True, False, True]})
    scan = DataScan(data=df)
    d = scan.to_dict()
    restored = DataScan.from_dict(d)

    orig_stats = {s.name: s.val for s in scan.profile.column_profiles[0].statistics}
    rest_stats = {s.name: s.val for s in restored.profile.column_profiles[0].statistics}
    assert orig_stats["freqs"] == rest_stats["freqs"]
