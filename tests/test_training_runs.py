import math
import os
import statistics

import pandas as pd
import polars as pl
import pytest

import pointblank as pb
from pointblank._baseline import _method_stats, _range_from_stats, _rolling_ranges

_TBL_TYPES = ["polars", "lazy", "pandas", "duckdb", "sqlite", "pyspark"]
_LAZY_TYPES = {"duckdb", "sqlite", "pyspark"}

# Two outliers (rows 9 and 12) and a missing value (row 11), in order of `step`
_SERIES = pl.DataFrame(
    {
        "id": list(range(1, 13)),
        "step": [10 * i for i in range(1, 13)],
        "x": [1.00, 1.02, 0.98, 1.01, 0.99, 1.03, 0.97, 1.00, 5.00, 1.01, None, -3.00],
    }
)

# Three reference runs of a training job and a candidate run that drifts from step 400 on
_STEPS = [100, 200, 300, 400, 500, 600]
_RUNS = [
    pl.DataFrame({"step": _STEPS, "loss": [2.95, 2.41, 2.10, 1.92, 1.80, 1.71]}),
    pl.DataFrame({"step": _STEPS, "loss": [3.02, 2.45, 2.13, 1.90, 1.82, 1.73]}),
    pl.DataFrame({"step": _STEPS, "loss": [2.98, 2.39, 2.08, 1.94, 1.79, 1.70]}),
]
_CANDIDATE = pl.DataFrame(
    {
        "id": list(range(1, 7)),
        "step": _STEPS,
        "loss": [2.99, 2.43, 2.11, 2.02, 1.95, 1.90],
    }
)


def _spark_tbl(tbl: pl.DataFrame):
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    try:
        spark = (
            SparkSession.builder.appName("PointblankTrainingRunsTests")
            .master("local[1]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
    except Exception:  # pragma: no cover
        pytest.skip("PySpark can't start")
    spark_types = {pl.Int64: "long", pl.Float64: "double", pl.String: "string"}
    schema = ", ".join(f"{name} {spark_types[dtype]}" for name, dtype in tbl.schema.items())
    return spark.createDataFrame(tbl.rows(), schema=schema)


_SQLITE_COUNT = [0]


def _tbl(tbl_type: str, tbl: pl.DataFrame):
    if tbl_type == "polars":
        return tbl
    if tbl_type == "lazy":
        return tbl.lazy()
    if tbl_type == "pandas":
        # (a non-default index, which the results must follow)
        return tbl.to_pandas().set_axis([10 * (i + 1) for i in range(tbl.height)])
    if tbl_type == "duckdb":
        ibis = pytest.importorskip("ibis")
        return ibis.memtable(tbl)
    if tbl_type == "sqlite":
        ibis = pytest.importorskip("ibis")
        _SQLITE_COUNT[0] += 1
        return ibis.sqlite.connect().create_table(f"runs_tbl_{_SQLITE_COUNT[0]}", tbl.to_pandas())
    return _spark_tbl(tbl)


def _as_polars(tbl) -> pl.DataFrame:
    if isinstance(tbl, pl.DataFrame):
        return tbl
    if isinstance(tbl, pl.LazyFrame):
        return tbl.collect()
    if isinstance(tbl, pd.DataFrame):
        return pl.from_pandas(tbl)
    if hasattr(tbl, "toPandas"):
        return pl.from_pandas(tbl.toPandas())
    if hasattr(tbl, "to_polars"):
        return tbl.to_polars()
    return pl.from_arrow(tbl)


def _failing(validation: pb.Validate, i: int = 1) -> list[int]:
    step = validation.validation_info[i - 1]
    assert step.eval_error is None, validation.get_notes(i)
    extract = _as_polars(validation.get_data_extracts(i=i, frame=True))
    return sorted(extract["id"].to_list())


def _units(validation: pb.Validate, i: int = 1):
    step = validation.validation_info[i - 1]
    assert step.eval_error is None, validation.get_notes(i)
    return step.n, step.n_passed, step.n_failed


def _note(validation: pb.Validate, key: str, i: int = 1) -> str:
    return validation.get_note(i, key, format="text")


def _error_note(validation: pb.Validate, i: int = 1) -> str:
    step = validation.validation_info[i - 1]
    assert step.eval_error
    return " ".join(str(note["text"]) for note in (step.notes or {}).values())


def _expected_failing(
    method, k, candidate, runs, atol=0, rtol=0, min_runs=2, spread="key", keys=("step",)
):
    """The failing rows of `col_vals_within_runs()` found in Python, step by step."""
    by_key = {}
    for run in runs:
        for r in run.iter_rows(named=True):
            by_key.setdefault(tuple(r[c] for c in keys), []).append(r["loss"])

    # The pooled standard deviation, relative to the mean, of the keys with a band
    ss = dof = 0
    for values in by_key.values():
        if len(values) >= min_runs and statistics.mean(values) != 0:
            ss += (len(values) - 1) * (statistics.stdev(values) / statistics.mean(values)) ** 2
            dof += len(values) - 1
    sd_rel = math.sqrt(ss / dof) if dof else 0

    failing = []
    for row in candidate.iter_rows(named=True):
        values = by_key.get(tuple(row[c] for c in keys), [])
        if len(values) < min_runs:
            failing.append(row["id"])
            continue
        if spread == "pooled":
            center = statistics.mean(values)
            half = k * sd_rel * abs(center) * math.sqrt(1 + 1 / len(values))
            low, high = center - half, center + half
        else:
            center, low, high = _range_from_stats(method, k, _method_stats(method, values))
        floor = atol + rtol * abs(center)
        if not (low - floor - 1e-9 <= row["loss"] <= high + floor + 1e-9):
            failing.append(row["id"])
    return failing


# ---------------------------------------------------------------------------------------------
# col_vals_not_outlier()
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
@pytest.mark.parametrize(
    "method, expected",
    [("mad", [9, 11, 12]), ("iqr", [9, 11, 12]), ("zscore", [11])],
)
def test_not_outlier_whole_column(tbl_type, method, expected):
    validation = (
        pb.Validate(data=_tbl(tbl_type, _SERIES))
        .col_vals_not_outlier(columns="x", method=method)
        .interrogate()
    )

    assert _failing(validation) == expected
    assert _units(validation) == (12, 12 - len(expected), len(expected))
    assert "1 row had a missing value (null or NaN) and failed" in _note(validation, "outliers")


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
def test_not_outlier_whole_column_range(tbl_type):
    validation = (
        pb.Validate(data=_tbl(tbl_type, _SERIES))
        .col_vals_not_outlier(columns="x", method="mad", na_pass=True)
        .interrogate()
    )

    # The median of the 11 values is 1 and their MAD is 0.02
    assert _note(validation, "outliers").startswith(
        "The normal range is 0.911 to 1.089: the median of the 11 values (1) plus or minus 3 "
        "scaled median absolute deviations (MAD = 0.02)."
    )
    assert _failing(validation) == [9, 12]


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
def test_not_outlier_rolling(tbl_type):
    validation = (
        pb.Validate(data=_tbl(tbl_type, _SERIES))
        .col_vals_not_outlier(columns="x", method="zscore", window=3, order_by="step")
        .interrogate()
    )

    # The spike at row 9 widens the range of the rows after it, so only it fails (with the
    # missing value)
    assert _failing(validation) == [9, 11]
    assert "3 rows had fewer than 3 values before them" in _note(validation, "outliers")

    values = _SERIES["x"].to_list()
    expected = [
        i + 1
        for i, (value, bound) in enumerate(zip(values, _rolling_ranges("zscore", 3, values, 3)))
        if value is None or (bound is not None and not bound[0] <= value <= bound[1])
    ]
    assert _failing(validation) == expected


@pytest.mark.parametrize("tbl_type", ["polars", "lazy", "pandas", "duckdb", "pyspark"])
def test_not_outlier_rolling_in_order_by_order(tbl_type):
    shuffled = _SERIES.sample(fraction=1.0, shuffle=True, seed=7)
    validation = (
        pb.Validate(data=_tbl(tbl_type, shuffled))
        .col_vals_not_outlier(columns="x", method="zscore", window=3, order_by="step")
        .interrogate()
    )

    assert _failing(validation) == [9, 11]


@pytest.mark.parametrize("tbl_type", ["polars", "pandas"])
def test_not_outlier_rolling_in_row_order(tbl_type):
    validation = (
        pb.Validate(data=_tbl(tbl_type, _SERIES))
        .col_vals_not_outlier(columns="x", method="zscore", window=3)
        .interrogate()
    )

    assert _failing(validation) == [9, 11]
    assert "of the 3 values before it" in _note(validation, "outliers")


@pytest.mark.parametrize("tbl_type", ["duckdb", "sqlite", "pyspark"])
def test_not_outlier_rolling_needs_order_by_on_lazy_tables(tbl_type):
    validation = (
        pb.Validate(data=_tbl(tbl_type, _SERIES))
        .col_vals_not_outlier(columns="x", window=3)
        .interrogate()
    )

    assert "use order_by=" in _error_note(validation)


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
def test_not_outlier_order_by_with_ties_or_missing_values(tbl_type):
    ties = _SERIES.with_columns(step=pl.Series([10, 10] + [10 * i for i in range(3, 13)]))
    missing = _SERIES.with_columns(step=pl.Series([None] + [10 * i for i in range(2, 13)]))

    with_ties = (
        pb.Validate(data=_tbl(tbl_type, ties))
        .col_vals_not_outlier(columns="x", window=3, order_by="step")
        .interrogate()
    )
    with_missing = (
        pb.Validate(data=_tbl(tbl_type, missing))
        .col_vals_not_outlier(columns="x", window=3, order_by="step")
        .interrogate()
    )

    assert "have ties (e.g., 10)" in _error_note(with_ties)
    assert "have a missing value" in _error_note(with_missing)


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
@pytest.mark.parametrize("method", ["mad", "iqr", "zscore"])
def test_not_outlier_spread_of_zero(tbl_type, method):
    # With no spread, the normal range is just the center (as in `pb.anomaly()`)
    tbl = pl.DataFrame({"id": [1, 2, 3, 4, 5], "x": [2.0, 2.0, 2.0, 2.0, 2.0]})
    validation = (
        pb.Validate(data=_tbl(tbl_type, tbl))
        .col_vals_not_outlier(columns="x", method=method)
        .col_vals_not_outlier(columns="x", method=method, window=2, order_by="id")
        .interrogate()
    )

    assert _units(validation, 1) == (5, 5, 0)
    assert _units(validation, 2) == (5, 5, 0)

    tbl = pl.DataFrame({"id": [1, 2, 3, 4, 5], "x": [2.0, 2.0, 2.0, 2.0, 2.1]})
    validation = (
        pb.Validate(data=_tbl(tbl_type, tbl))
        .col_vals_not_outlier(columns="x", method="mad")
        .col_vals_not_outlier(columns="x", method=method, window=2, order_by="id")
        .interrogate()
    )

    assert _failing(validation, 1) == [5]
    assert _failing(validation, 2) == [5]


def test_not_outlier_nan_and_na_pass():
    tbl = _SERIES.with_columns(x=pl.col("x").fill_null(float("nan")))
    validation = (
        pb.Validate(data=tbl)
        .col_vals_not_outlier(columns="x")
        .col_vals_not_outlier(columns="x", na_pass=True)
        .interrogate()
    )

    # A NaN is a missing value, not an outlier, and doesn't move the normal range
    assert _failing(validation, 1) == [9, 11, 12]
    assert _failing(validation, 2) == [9, 12]
    assert "passed with `na_pass=True`" in _note(validation, "outliers", i=2)


def test_not_outlier_all_missing():
    tbl = pl.DataFrame({"id": [1, 2], "x": [None, None]}, schema={"id": pl.Int64, "x": pl.Float64})
    validation = (
        pb.Validate(data=tbl)
        .col_vals_not_outlier(columns="x")
        .col_vals_not_outlier(columns="x", na_pass=True)
        .interrogate()
    )

    assert _units(validation, 1) == (2, 0, 2)
    assert _units(validation, 2) == (2, 2, 0)


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
def test_not_outlier_infinite_values(tbl_type):
    # The outliers of `_SERIES` made infinite: they fail, and aren't in any normal range (which
    # was infinite, not a number, or an error, depending on the backend)
    x = _SERIES["x"].to_list()
    x[8], x[11] = float("inf"), float("-inf")
    tbl = _SERIES.with_columns(x=pl.Series(x))
    validation = (
        pb.Validate(data=_tbl(tbl_type, tbl))
        .col_vals_not_outlier(columns="x", method="mad")
        .col_vals_not_outlier(columns="x", method="iqr")
        .col_vals_not_outlier(columns="x", method="zscore")
        .col_vals_not_outlier(columns="x", window=3, order_by="step")
        .col_vals_not_outlier(columns="x", method="zscore", window=3, order_by="step")
        .interrogate()
    )

    for i in range(1, 6):
        assert _failing(validation, i) == [9, 11, 12]
    assert "the mean of the 9 values (1.001)" in _note(validation, "outliers", i=3)


def test_not_outlier_only_infinite_values():
    tbl = pl.DataFrame({"id": [1, 2, 3], "x": [float("inf"), float("-inf"), None]})
    validation = (
        pb.Validate(data=tbl)
        .col_vals_not_outlier(columns="x")
        .col_vals_not_outlier(columns="x", na_pass=True)
        .interrogate()
    )

    # With no finite values there's no normal range, and an infinite value still fails
    assert _failing(validation, 1) == [1, 2, 3]
    assert _failing(validation, 2) == [1, 2]


def test_not_outlier_k_segments_and_pre():
    tbl = pl.concat(
        [
            _SERIES.with_columns(grp=pl.lit("a")),
            _SERIES.with_columns(grp=pl.lit("b"), x=pl.col("x") * 100, id=pl.col("id") + 100),
        ]
    )
    validation = (
        pb.Validate(data=tbl)
        .col_vals_not_outlier(columns="x", segments="grp")
        .col_vals_not_outlier(columns="x", k=1000)
        .col_vals_not_outlier(columns="x", pre=lambda df: df.filter(pl.col("grp") == "a"))
        .interrogate()
    )

    # Each segment is a step, with its own normal range
    assert _failing(validation, 1) == [9, 11, 12]
    assert _failing(validation, 2) == [109, 111, 112]
    assert _failing(validation, 3) == [11, 111]
    assert _failing(validation, 4) == [9, 11, 12]


def test_not_outlier_errors():
    validation = (
        pb.Validate(data=_SERIES.with_columns(s=pl.lit("a")))
        .col_vals_not_outlier(columns="s")
        .col_vals_not_outlier(columns="nope")
        .col_vals_not_outlier(columns="x", window=3, order_by="nope")
        .interrogate()
    )

    assert "needs a numeric column" in _error_note(validation, 1)
    assert validation.validation_info[1].eval_error
    assert validation.validation_info[2].eval_error


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"method": "sigma"}, "method="),
        ({"k": 0}, "k="),
        ({"k": -1}, "k="),
        ({"window": 1}, "window="),
        ({"window": 2.5}, "window="),
        ({"window": 3, "order_by": 1}, "order_by="),
    ],
)
def test_not_outlier_argument_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        pb.Validate(data=_SERIES).col_vals_not_outlier(columns="x", **kwargs)


def test_not_outlier_reports():
    validation = (
        pb.Validate(data=_SERIES, tbl_name="series")
        .col_vals_not_outlier(columns="x", brief=True)
        .col_vals_not_outlier(columns="x", method="zscore", window=3, order_by="step", brief=True)
        .interrogate()
    )

    assert validation.validation_info[0].autobrief == (
        "Expect that the values in `x` aren't outliers (MAD, k = 3)."
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "col_vals_not_outlier" in html
    assert validation.get_step_report(i=1) is not None

    report = validation.get_json_report()
    assert '"col_vals_not_outlier"' in report

    french = (
        pb.Validate(data=_SERIES, lang="fr")
        .col_vals_not_outlier(columns="x", brief=True)
        .interrogate()
    )
    assert french.validation_info[0].autobrief == (
        "On s'attend à ce que les valeurs de `x` ne soient pas des valeurs aberrantes (MAD, k = 3)."
    )


# ---------------------------------------------------------------------------------------------
# col_vals_within_runs()
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
def test_within_runs(tbl_type):
    validation = (
        pb.Validate(data=_tbl(tbl_type, _CANDIDATE))
        .col_vals_within_runs(columns="loss", runs=_RUNS, keys="step")
        .interrogate()
    )

    # The candidate drifts from step 400 on, and is outside the bands of the pooled spread (1.08%
    # of the mean) from step 500 on
    assert _failing(validation) == [5, 6]
    assert _failing(validation) == _expected_failing(
        "zscore", 5, _CANDIDATE, _RUNS, spread="pooled"
    )
    assert _units(validation) == (6, 4, 2)
    assert _note(validation, "within_runs") == (
        "Each value was compared with the band of the 3 reference runs at its `step`: the mean of "
        "the runs' values plus or minus 5 standard deviations (times √(1 + 1/n) for the n values "
        "at the key), with a standard deviation of 1.08% of the mean, pooled from 6 keys."
    )
    info = validation.validation_info[0].val_info
    assert info["spread"] == "pooled" and info["k"] == 5 and info["n_pooled"] == 6


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
def test_within_runs_spread_of_each_key(tbl_type):
    validation = (
        pb.Validate(data=_tbl(tbl_type, _CANDIDATE))
        .col_vals_within_runs(columns="loss", runs=_RUNS, keys="step", spread="key")
        .interrogate()
    )

    # The band at step 400 is 1.86 to 1.98 (the mean plus or minus 3 of the runs' SDs at the step)
    assert _failing(validation) == [4, 5, 6]
    assert _note(validation, "within_runs") == (
        "Each value was compared with the band of the 3 reference runs at its `step`: the mean of "
        "the runs' values plus or minus 3 standard deviations."
    )
    assert validation.validation_info[0].val_info["spread"] == "key"


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
@pytest.mark.parametrize(
    "method, k, atol, rtol, spread",
    [
        ("zscore", None, 0, 0, None),
        ("zscore", 2, 0, 0, None),
        ("zscore", None, 0, 0.01, "pooled"),
        ("zscore", None, 0, 0, "key"),
        ("zscore", 1, 0.05, 0, "key"),
        ("mad", None, 0, 0, None),
        ("mad", 10, 0, 0.01, None),
        ("iqr", None, 0, 0, "key"),
        ("iqr", 3, 0.02, 0, None),
        ("range", None, 0, 0, None),
        ("range", 0.5, 0, 0, None),
        ("range", None, 0.05, 0.01, None),
    ],
)
def test_within_runs_methods(tbl_type, method, k, atol, rtol, spread):
    validation = (
        pb.Validate(data=_tbl(tbl_type, _CANDIDATE))
        .col_vals_within_runs(
            columns="loss",
            runs=_RUNS,
            keys="step",
            method=method,
            k=k,
            spread=spread,
            atol=atol,
            rtol=rtol,
        )
        .interrogate()
    )

    spread = spread or ("pooled" if method == "zscore" else "key")
    if k is None:
        k = 5 if spread == "pooled" else {"mad": 3, "iqr": 1.5, "zscore": 3, "range": 0}[method]
    assert _failing(validation) == _expected_failing(
        method, k, _CANDIDATE, _RUNS, atol, rtol, spread=spread
    )


@pytest.mark.parametrize("tbl_type", ["pandas", "duckdb", "sqlite", "pyspark"])
def test_within_runs_runs_on_the_same_backend(tbl_type):
    validation = (
        pb.Validate(data=_tbl(tbl_type, _CANDIDATE))
        .col_vals_within_runs(
            columns="loss", runs=[_tbl(tbl_type, run) for run in _RUNS], keys="step"
        )
        .interrogate()
    )

    assert _failing(validation) == [5, 6]


def test_within_runs_runs_on_other_backends():
    ibis = pytest.importorskip("ibis")
    runs = [_RUNS[0].to_pandas(), _RUNS[1].lazy(), ibis.memtable(_RUNS[2])]
    for data in (_CANDIDATE, _CANDIDATE.lazy(), _CANDIDATE.to_pandas(), ibis.memtable(_CANDIDATE)):
        validation = (
            pb.Validate(data=data)
            .col_vals_within_runs(columns="loss", runs=runs, keys="step")
            .interrogate()
        )
        assert _failing(validation) == [5, 6]


def test_within_runs_runs_as_files_and_functions(tmp_path):
    paths = []
    for i, run in enumerate(_RUNS):
        path = tmp_path / f"run_{i}.csv"
        run.write_csv(path)
        paths.append(str(path))

    validation = (
        pb.Validate(data=_CANDIDATE)
        .col_vals_within_runs(columns="loss", runs=paths, keys="step")
        .col_vals_within_runs(
            columns="loss", runs=[lambda run=run: run for run in _RUNS], keys="step"
        )
        .col_vals_within_runs(
            columns="loss", runs=[str(tmp_path / "nope.csv"), *paths], keys="step"
        )
        .interrogate()
    )

    assert _failing(validation, 1) == [5, 6]
    assert _failing(validation, 2) == [5, 6]
    assert "Reference run 1" in _error_note(validation, 3)
    assert "couldn't be loaded" in _error_note(validation, 3)


def test_within_runs_pre_is_applied_to_the_runs():
    def renamed(tbl):
        return tbl.rename({"train_loss": "loss"})

    runs = [run.rename({"loss": "train_loss"}) for run in _RUNS]
    validation = (
        pb.Validate(data=_CANDIDATE.rename({"loss": "train_loss"}))
        .col_vals_within_runs(columns="loss", runs=runs, keys="step", pre=renamed)
        .interrogate()
    )

    assert _failing(validation) == [5, 6]


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
def test_within_runs_keys_without_a_band(tbl_type):
    # Step 600 is in one run only, and step 700 in none
    runs = [_RUNS[0], _RUNS[1].filter(pl.col("step") < 600), _RUNS[2].filter(pl.col("step") < 600)]
    candidate = pl.concat(
        [
            _CANDIDATE.with_columns(loss=pl.Series([2.99, 2.43, 2.11, 1.92, 1.81, 1.72])),
            pl.DataFrame({"id": [7], "step": [700], "loss": [1.65]}),
        ]
    )
    validation = (
        pb.Validate(data=_tbl(tbl_type, candidate))
        .col_vals_within_runs(columns="loss", runs=runs, keys="step")
        .col_vals_within_runs(columns="loss", runs=runs, keys="step", min_runs=3)
        .interrogate()
    )

    assert _failing(validation, 1) == [6, 7]
    assert "2 rows had a key with fewer than 2 reference values" in _note(
        validation, "within_runs", i=1
    )
    assert _failing(validation, 2) == [6, 7]
    assert "fewer than 3 reference values" in _note(validation, "within_runs", i=2)


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
def test_within_runs_missing_values_and_keys(tbl_type):
    candidate = _CANDIDATE.with_columns(
        loss=pl.Series([2.99, None, 2.11, 1.92, 1.81, 1.72]),
        step=pl.Series([100, 200, 300, 400, 500, None]),
    )
    # A run's missing value is left out of the band
    runs = [_RUNS[0].with_columns(loss=pl.Series([None, 2.41, 2.10, 1.92, 1.80, 1.71])), *_RUNS[1:]]
    validation = (
        pb.Validate(data=_tbl(tbl_type, candidate))
        .col_vals_within_runs(columns="loss", runs=runs, keys="step")
        .col_vals_within_runs(columns="loss", runs=runs, keys="step", na_pass=True)
        .interrogate()
    )

    assert _failing(validation, 1) == [2, 6]
    assert _failing(validation, 2) == [6]
    note = _note(validation, "within_runs", i=2)
    assert "1 row had a key with fewer than 2 reference values (or a missing key)" in note
    assert "1 row had a missing value (null or NaN) and passed with `na_pass=True`" in note


def test_within_runs_nan_values():
    candidate = _CANDIDATE.with_columns(
        loss=pl.Series([2.99, float("nan"), 2.11, 1.92, 1.81, 1.72])
    )
    runs = [_RUNS[0].with_columns(loss=pl.Series([2.95, float("nan"), 2.10, 1.92, 1.80, 1.71]))]
    validation = (
        pb.Validate(data=candidate)
        .col_vals_within_runs(columns="loss", runs=[*runs, *_RUNS[1:]], keys="step")
        .interrogate()
    )

    assert _failing(validation) == [2]


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
def test_within_runs_infinite_values_in_a_run(tbl_type):
    # An infinite value in a run is left out of the band, as a missing value is (it made the band
    # or the pooled spread infinite, or not a number, or was an error, depending on the backend)
    def validate(runs):
        return (
            pb.Validate(data=_tbl(tbl_type, _CANDIDATE))
            .col_vals_within_runs(columns="loss", runs=runs, keys="step")
            .col_vals_within_runs(columns="loss", runs=runs, keys="step", spread="key")
            .col_vals_within_runs(columns="loss", runs=runs, keys="step", method="iqr")
            .interrogate()
        )

    loss = _RUNS[0]["loss"].to_list()
    with_inf, with_null = list(loss), list(loss)
    with_inf[1], with_inf[5] = float("inf"), float("-inf")
    with_null[1] = with_null[5] = None
    infinite = validate([_RUNS[0].with_columns(loss=pl.Series(with_inf)), *_RUNS[1:]])
    missing = validate([_RUNS[0].with_columns(loss=pl.Series(with_null)), *_RUNS[1:]])

    for i in (1, 2, 3):
        assert _failing(infinite, i) == _failing(missing, i)
    assert _failing(infinite, 1) == [5, 6]


def test_within_runs_pyarrow_string_keys():
    # Polars gives pyarrow tables with `large_string` columns, which a join can't match with the
    # `string` keys of a band made by Narwhals (for a method found in Python, or for runs on
    # another backend)
    pa = pytest.importorskip("pyarrow")
    candidate = _CANDIDATE.with_columns(split=pl.lit("train"))
    runs = [run.with_columns(split=pl.lit("train")) for run in _RUNS]
    keys = ["step", "split"]

    def failing(data, runs, **kwargs):
        validation = (
            pb.Validate(data=data)
            .col_vals_within_runs(columns="loss", runs=runs, keys=keys, **kwargs)
            .interrogate()
        )
        return _failing(validation)

    expected = failing(candidate, runs, method="iqr")
    arrow_runs = [run.to_arrow() for run in runs]
    string_runs = [
        table.set_column(2, "split", table["split"].cast(pa.string())) for table in arrow_runs
    ]
    assert candidate.to_arrow().schema.field("split").type == pa.large_string()
    assert string_runs[0].schema.field("split").type == pa.string()
    assert failing(candidate.to_arrow(), arrow_runs, method="iqr") == expected
    assert failing(candidate.to_arrow(), string_runs, method="iqr") == expected
    assert failing(candidate.to_arrow(), runs) == failing(candidate, runs) == [5, 6]


@pytest.mark.parametrize("tbl_type", ["polars", "pyspark"])
def test_within_runs_segments(tbl_type):
    candidate = _CANDIDATE.with_columns(half=pl.Series(["a", "a", "a", "b", "b", "b"]))
    runs = [_tbl(tbl_type, run) for run in _RUNS]
    validation = (
        pb.Validate(data=_tbl(tbl_type, candidate))
        .col_vals_within_runs(columns="loss", runs=runs, keys="step", segments="half")
        .interrogate()
    )

    assert _failing(validation, 1) == []
    assert _failing(validation, 2) == [5, 6]

    # The segments' steps share the runs (a PySpark DataFrame can't be copied)
    for step in validation.validation_info:
        assert all(a is b for a, b in zip(step.values["runs"], runs))


def test_within_runs_function_that_raises():
    def broken():
        raise RuntimeError("no such run")

    validation = (
        pb.Validate(data=_CANDIDATE)
        .col_vals_within_runs(columns="loss", runs=[broken, *_RUNS[1:]], keys="step")
        .col_vals_within_runs(columns="loss", runs=_RUNS, keys="step")
        .interrogate()
    )

    assert "The function for reference run 1 couldn't be called (RuntimeError: no such run)" in (
        _error_note(validation, 1)
    )
    assert _failing(validation, 2) == [5, 6]


def test_within_runs_several_keys():
    runs = [
        pl.concat(
            [
                run.with_columns(seed=pl.lit(1)),
                run.with_columns(seed=pl.lit(2), loss=pl.col("loss") + 1),
            ]
        )
        for run in _RUNS
    ]
    candidate = pl.concat(
        [
            _CANDIDATE.with_columns(seed=pl.lit(1)),
            _CANDIDATE.with_columns(seed=pl.lit(2), loss=pl.col("loss") + 1, id=pl.col("id") + 6),
        ]
    )
    validation = (
        pb.Validate(data=candidate)
        .col_vals_within_runs(columns="loss", runs=runs, keys=["step", "seed"])
        .interrogate()
    )

    # (the spread is pooled from the keys of both seeds)
    assert _failing(validation) == _expected_failing(
        "zscore", 5, candidate, runs, spread="pooled", keys=("step", "seed")
    )
    assert _failing(validation) == [5, 6, 12]
    assert "at its `step`, `seed`" in _note(validation, "within_runs")
    assert "pooled from 12 keys" in _note(validation, "within_runs")


def test_within_runs_spread_of_zero():
    runs = [pl.DataFrame({"step": [1, 2], "loss": [1.5, 1.5]}) for _ in range(3)]
    candidate = pl.DataFrame({"id": [1, 2], "step": [1, 2], "loss": [1.5, 1.5000001]})
    validation = (
        pb.Validate(data=candidate)
        .col_vals_within_runs(columns="loss", runs=runs, keys="step")
        .col_vals_within_runs(columns="loss", runs=runs, keys="step", atol=1e-3)
        .interrogate()
    )

    # With no spread, the band is just the runs' value (unless atol= or rtol= widen it)
    assert _failing(validation, 1) == [2]
    assert _failing(validation, 2) == []


def test_within_runs_pooled_spread_skips_means_of_zero():
    # A key whose runs' mean is 0 has no relative spread, so it isn't pooled (and its band is 0)
    runs = [
        pl.DataFrame({"step": [1, 2, 3], "loss": [-0.1, 1.0, 2.0]}),
        pl.DataFrame({"step": [1, 2, 3], "loss": [0.1, 1.1, 2.2]}),
    ]
    candidate = pl.DataFrame({"id": [1, 2, 3], "step": [1, 2, 3], "loss": [0.0, 1.05, 3.5]})
    validation = (
        pb.Validate(data=candidate)
        .col_vals_within_runs(columns="loss", runs=runs, keys="step")
        .interrogate()
    )

    assert _failing(validation) == _expected_failing("zscore", 5, candidate, runs, spread="pooled")
    assert _failing(validation) == [3]
    assert validation.validation_info[0].val_info["n_pooled"] == 2

    # With no key to pool from, the spread is 0
    flat = [pl.DataFrame({"step": [1], "loss": [0.0]}) for _ in range(2)]
    validation = (
        pb.Validate(data=candidate.head(1))
        .col_vals_within_runs(columns="loss", runs=flat, keys="step")
        .interrogate()
    )
    assert _units(validation) == (1, 1, 0)
    assert "a standard deviation of 0, as no key had values to pool" in _note(
        validation, "within_runs"
    )


def test_within_runs_pooled_band_in_python():
    # The band found in Python (for a backend without a statistic) is that of the backend
    import narwhals as nw

    from pointblank._interrogation import _band_table, _python_band

    stacked = nw.from_native(
        pl.concat([run.select("step", pb_value_="loss") for run in _RUNS]).with_columns(
            pl.col("pb_value_").cast(pl.Float64)
        )
    )
    config = {"min_runs": 2, "rtol": 0.01}
    target = nw.from_native(_CANDIDATE)
    for spread in ("pooled", "key"):
        band, *_, pooled = _band_table(stacked, ["step"], "pb_value_", "zscore", 5, spread, config)
        band_py, *_, pooled_py = _python_band(
            target, stacked, ["step"], "pb_value_", "zscore", 5, spread, config
        )
        one = band.to_native().sort("step")
        two = band_py.to_native().sort("step")
        for name in ("pb_lower_", "pb_upper_"):
            assert all(math.isclose(a, b) for a, b in zip(one[name].to_list(), two[name].to_list()))
        assert pooled.keys() == pooled_py.keys()
        if spread == "pooled":
            assert math.isclose(pooled["sd_rel"], pooled_py["sd_rel"])
            assert pooled["n_pooled"] == pooled_py["n_pooled"] == 6


def test_within_runs_column_names_in_the_way():
    candidate = _CANDIDATE.with_columns(pb_lower_=pl.lit(0.0), pb_upper_=pl.lit(0.0))
    validation = (
        pb.Validate(data=candidate)
        .col_vals_within_runs(columns="loss", runs=_RUNS, keys="step")
        .interrogate()
    )

    assert _failing(validation) == [5, 6]


@pytest.mark.parametrize("tbl_type", ["polars", "duckdb"])
def test_within_runs_errors_in_the_runs(tbl_type):
    def validate(runs, columns="loss"):
        return (
            pb.Validate(data=_tbl(tbl_type, _CANDIDATE.with_columns(name=pl.lit("a"))))
            .col_vals_within_runs(columns=columns, runs=runs, keys="step")
            .interrogate()
        )

    no_column = validate([_RUNS[0], _RUNS[1].rename({"loss": "val"})])
    repeated = validate([_RUNS[0], pl.concat([_RUNS[1], _RUNS[1].head(1)])])
    not_a_table = validate([_RUNS[0], 5])
    text = validate([_RUNS[0], _RUNS[1].with_columns(loss=pl.lit("x"))])
    not_numeric = validate(_RUNS, columns="name")
    no_key = validate([_RUNS[0], _RUNS[1].rename({"step": "it"})])

    assert "Reference run 2 of the col_vals_within_runs() step has no column 'loss'" in (
        _error_note(no_column)
    )
    assert "more than one row for a key (step = 100)" in _error_note(repeated)
    assert "Reference run 2 must be a table" in _error_note(not_a_table)
    assert "column 'loss' of reference run 2 has dtype" in _error_note(text)
    assert "needs a numeric column" in _error_note(not_numeric)
    assert "has no column 'step'" in _error_note(no_key)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"runs": _RUNS[0]}, "runs="),
        ({"runs": [_RUNS[0]]}, "runs="),
        ({"keys": []}, "keys="),
        ({"keys": 1}, "keys="),
        ({"method": "sigma"}, "method="),
        ({"k": 0}, "k="),
        ({"k": -1, "method": "range"}, "k="),
        ({"spread": "run"}, "spread="),
        ({"spread": "pooled", "method": "mad"}, "needs `method='zscore'`"),
        ({"atol": -1}, "atol="),
        ({"rtol": float("inf")}, "rtol="),
        ({"min_runs": 1}, "min_runs="),
        ({"min_runs": 4}, "min_runs="),
        ({"min_runs": 2.0}, "min_runs="),
    ],
)
def test_within_runs_argument_errors(kwargs, match):
    arguments = {"columns": "loss", "runs": _RUNS, "keys": "step", **kwargs}
    with pytest.raises(ValueError, match=match):
        pb.Validate(data=_CANDIDATE).col_vals_within_runs(**arguments)


def test_within_runs_k_of_zero_for_range():
    validation = (
        pb.Validate(data=_CANDIDATE)
        .col_vals_within_runs(columns="loss", runs=_RUNS, keys="step", method="range", k=0)
        .interrogate()
    )

    assert _failing(validation) == _expected_failing("range", 0, _CANDIDATE, _RUNS)


def test_within_runs_reports():
    validation = (
        pb.Validate(data=_CANDIDATE, tbl_name="candidate")
        .col_vals_within_runs(
            columns="loss", runs=_RUNS, keys="step", method="range", atol=0.05, brief=True
        )
        .interrogate()
    )

    assert validation.validation_info[0].autobrief == (
        "Expect that the values in `loss` are within the spread of 3 reference runs at each "
        "`step` (range, atol = 0.05)."
    )
    assert _note(validation, "within_runs") == (
        "Each value was compared with the band of the 3 reference runs at its `step`: the lowest "
        "to the highest of the runs' values. Each band was widened on both sides by "
        "`atol = 0.05`."
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "3 RUNS" in html
    step_report = validation.get_step_report(i=1).as_raw_html()
    assert "within 3 runs" in step_report

    report = validation.get_json_report()
    assert "<polars table>" in report

    for lang in ("fr", "de", "ja"):
        localized = (
            pb.Validate(data=_CANDIDATE, lang=lang)
            .col_vals_within_runs(columns="loss", runs=_RUNS, keys="step", brief=True)
            .interrogate()
        )
        brief = localized.validation_info[0].autobrief
        assert "`loss`" in brief and "3" in brief and "Expect" not in brief


def test_within_runs_results_files(tmp_path):
    validation = (
        pb.Validate(data=_CANDIDATE, tbl_name="candidate")
        .col_vals_within_runs(columns="loss", runs=_RUNS, keys="step")
        .col_vals_not_outlier(columns="loss", window=3)
        .interrogate()
    )
    pb.write_results(validation, "results", path=tmp_path)
    (path,) = list(tmp_path.rglob("*.json"))

    read = pb.read_results(path)

    assert [s.assertion_type for s in read.validation_info] == [
        "col_vals_within_runs",
        "col_vals_not_outlier",
    ]
    assert [s.n_failed for s in read.validation_info] == [
        s.n_failed for s in validation.validation_info
    ]
    assert "3 RUNS" in read.get_tabular_report().as_raw_html()


# ---------------------------------------------------------------------------------------------
# YAML, code, and `Steps`
# ---------------------------------------------------------------------------------------------


def test_yaml_round_trip(tmp_path):
    paths = []
    for i, run in enumerate(_RUNS):
        path = tmp_path / f"run_{i}.csv"
        run.write_csv(path)
        paths.append(str(path))
    candidate = tmp_path / "candidate.csv"
    _CANDIDATE.write_csv(candidate)

    config = f"""
    tbl: {candidate}
    steps:
    - col_vals_not_outlier:
        columns: loss
        method: zscore
        window: 3
        order_by: step
    - col_vals_within_runs:
        columns: loss
        runs: [{", ".join(paths)}]
        keys: step
        method: range
        atol: 0.05
    - col_vals_within_runs:
        columns: loss
        runs: [{", ".join(paths)}]
        keys: step
        spread: key
    """

    validation = pb.yaml_interrogate(config)

    assert _units(validation, 1) == (6, 6, 0)
    assert _failing(validation, 2) == [4, 5, 6]
    assert _failing(validation, 3) == [4, 5, 6]

    written = validation.to_yaml()
    assert "keys: step" in written
    assert "method: range" in written
    assert written.count("spread: key") == 1
    assert "min_runs" not in written and "rtol" not in written

    # (the table is written as a placeholder, so it's given again)
    rebuilt = pb.yaml_interrogate(written.replace("tbl: your_data", f"tbl: {candidate}", 1))
    assert [s.n_failed for s in rebuilt.validation_info] == [
        s.n_failed for s in validation.validation_info
    ]

    code = pb.yaml_to_python(config)
    assert "col_vals_within_runs(" in code and 'keys="step"' in code
    assert "col_vals_not_outlier(" in code


def test_to_yaml_placeholders_for_tables():
    validation = pb.Validate(data=_CANDIDATE).col_vals_within_runs(
        columns="loss", runs=_RUNS, keys="step", min_runs=3
    )

    with pytest.warns(UserWarning):
        code = validation.to_code()
    assert "your_reference_run_1" in code
    assert "min_runs=3" in code
    assert "spread" not in code


def test_steps(tmp_path):
    paths = []
    for i, run in enumerate(_RUNS):
        path = tmp_path / f"run_{i}.csv"
        run.write_csv(path)
        paths.append(str(path))
    steps = (
        pb.Steps()
        .col_vals_not_outlier(columns="loss", method="mad")
        .col_vals_not_outlier(columns="loss", method="iqr")
        .col_vals_within_runs(columns="loss", runs=paths, keys="step")
        .col_vals_within_runs(columns="loss", runs=paths, keys="step", atol=0.1)
    )
    lines = repr(steps).splitlines()

    assert "method" not in lines[1]
    assert "method='iqr'" in lines[2]
    assert "atol" not in lines[3]
    assert "atol=0.1" in lines[4]

    validation = pb.Validate(data=_CANDIDATE).add_steps(steps).interrogate()
    # (the candidate's first loss is an outlier among its own values)
    assert [s.n_failed for s in validation.validation_info] == [1, 1, 2, 0]


def test_reference_bands_agree_with_the_python_ranges():
    # The bands found on the backend are the ranges of `pb.anomaly()`'s methods
    values = [r["loss"] for run in _RUNS for r in run.iter_rows(named=True) if r["step"] == 400]
    center, low, high = _range_from_stats("zscore", 3, _method_stats("zscore", values))
    assert math.isclose(center, 1.92)
    assert math.isclose(low, 1.86) and math.isclose(high, 1.98)


@pytest.mark.parametrize("tbl_type", _TBL_TYPES)
def test_within_runs_ignores_multiple_missing_keys_in_reference_runs(tbl_type):
    run_with_null_keys = pl.concat(
        [
            _RUNS[0],
            pl.DataFrame({"step": [None, None], "loss": [9.9, 8.8]}),
        ]
    )
    runs = [_tbl(tbl_type, run_with_null_keys), *[_tbl(tbl_type, r) for r in _RUNS[1:]]]
    validation = (
        pb.Validate(data=_tbl(tbl_type, _CANDIDATE))
        .col_vals_within_runs(columns="loss", runs=runs, keys="step")
        .interrogate()
    )

    assert validation.validation_info[0].eval_error is None
    assert _failing(validation) == [5, 6]


def test_within_runs_still_rejects_duplicate_complete_key_with_null_value():
    run_with_dup = pl.concat([_RUNS[0], pl.DataFrame({"step": [100], "loss": [None]})])
    runs = [run_with_dup, *_RUNS[1:]]
    validation = (
        pb.Validate(data=_CANDIDATE)
        .col_vals_within_runs(columns="loss", runs=runs, keys="step")
        .interrogate()
    )

    assert validation.validation_info[0].eval_error is not None
