"""
Compare what a step measures in the table with its values in earlier runs of the validation.
"""

from __future__ import annotations

import copy
import datetime
import glob
import math
import numbers
import statistics
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from pointblank._agg import is_valid_agg

if TYPE_CHECKING:
    from pointblank.validate import Validate, _ValidationInfo

__all__ = ["Anomaly", "Baseline", "anomaly", "baseline"]

# The statistics a baseline can take of the earlier values of a measure
_STATS = ("last", "mean", "median", "min", "max")

# The ways an anomaly check can find the normal range of a measure, and their default `k=`
_METHODS = ("mad", "iqr", "zscore")
_DEFAULT_K = {"mad": 3, "iqr": 1.5, "zscore": 3}

# The default `k=` of `col_vals_within_runs()` with a pooled spread: a run is checked at each of
# its keys, so a value of a good run should be rare outside its band
_POOLED_K = 5

# The scale that makes the median absolute deviation of normally distributed values an estimate of
# their standard deviation
_MAD_SCALE = 1.4826

# The methods whose expected value can be a baseline, and the argument that takes it
_BASELINE_ARGS = {"row_count_match": "count", "col_count_match": "count", "col_pct_null": "p"}


def _runs_settings(
    method: str, spread: str | None, k: int | float | None
) -> tuple[str, int | float]:
    """
    Get the spread (`"pooled"` or `"key"`) and the `k=` of a `col_vals_within_runs()` step: by
    default, the spread is pooled for `"zscore"` and found at each key for the other methods, and
    `k=` is 5 for a pooled spread and that of `anomaly()` otherwise (0 for `"range"`).
    """
    if spread is None:
        spread = "pooled" if method == "zscore" else "key"
    if k is None:
        k = _POOLED_K if spread == "pooled" else _DEFAULT_K.get(method, 0)
    return spread, k


def _pooled_relative_sd(groups: list[tuple[int, float, float]]) -> tuple[float, int]:
    """
    Get the pooled standard deviation of values relative to their means, from the number of
    values, the mean, and the sample standard deviation of each group (a group with a mean of 0
    has no relative spread and isn't used), and the number of groups it was pooled from.
    """
    ss = df = 0.0
    n_groups = 0
    for n, mean, sd in groups:
        if n < 2 or mean == 0:
            continue
        ss += (n - 1) * (sd / mean) ** 2
        df += n - 1
        n_groups += 1
    return (math.sqrt(ss / df) if df else 0.0), n_groups


def _check_positive_int(name: str, value: Any, optional: bool = False) -> None:
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"`{name}=` must be a positive integer, not {value!r}.")


class _HistoryMarker:
    """
    The base of the markers for an expected value that's found in the history of the validation:
    `Baseline` (a value) and `Anomaly` (a range).
    """

    __slots__ = ()

    # The name of the function that makes the marker (as in `pb.baseline()`)
    _name: ClassVar[str]

    def _args(self, quote: str) -> str:  # pragma: no cover
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self._name}({self._args(quote=chr(39))})"

    def _to_code(self) -> str:
        return f"pb.{self._name}({self._args(quote=chr(34))})"


@dataclass(frozen=True, repr=False)
class Baseline(_HistoryMarker):
    """
    A marker for an expected value that's found in the history of the validation.

    This is made by [`baseline()`](`pointblank.baseline`) and resolved to a number when the
    validation is interrogated (see `Validate(history=)`).
    """

    _name: ClassVar[str] = "baseline"

    stat: Literal["last", "mean", "median", "min", "max"] = "last"
    window: int | None = None
    min_runs: int = 1

    def __post_init__(self) -> None:
        if self.stat not in _STATS:
            raise ValueError(
                f"`stat=` must be one of {', '.join(repr(s) for s in _STATS)}, not {self.stat!r}."
            )
        _check_positive_int("window", self.window, optional=True)
        _check_positive_int("min_runs", self.min_runs)
        if self.window is not None and self.min_runs > self.window:
            raise ValueError(
                f"`min_runs=` ({self.min_runs}) can't be more than `window=` ({self.window}), "
                "since only the last `window=` runs are used."
            )

    def _args(self, quote: str) -> str:
        # The arguments that differ from the defaults, as code
        args = []
        if self.stat != "last":
            args.append(f"stat={quote}{self.stat}{quote}")
        if self.window is not None:
            args.append(f"window={self.window}")
        if self.min_runs != 1:
            args.append(f"min_runs={self.min_runs}")
        return ", ".join(args)


@dataclass(frozen=True, repr=False)
class Anomaly(_HistoryMarker):
    """
    A marker for a range of expected values (the normal range of a measure) that's found in the
    history of the validation.

    This is made by [`anomaly()`](`pointblank.anomaly`) and resolved to a range when the validation
    is interrogated (see `Validate(history=)`).
    """

    _name: ClassVar[str] = "anomaly"

    window: int | None = 30
    method: Literal["mad", "iqr", "zscore"] = "mad"
    k: float | None = None
    min_runs: int = 5

    def __post_init__(self) -> None:
        if self.method not in _METHODS:
            raise ValueError(
                f"`method=` must be one of {', '.join(repr(m) for m in _METHODS)}, not "
                f"{self.method!r}."
            )
        _check_positive_int("window", self.window, optional=True)
        _check_positive_int("min_runs", self.min_runs)
        if self.k is not None:
            if (
                isinstance(self.k, bool)
                or not isinstance(self.k, numbers.Real)
                or not math.isfinite(self.k)
                or self.k <= 0
            ):
                raise ValueError(f"`k=` must be a positive number, not {self.k!r}.")
            # Keep `k=` as a plain number (e.g., not a NumPy float), so that it renders as code
            object.__setattr__(
                self, "k", int(self.k) if isinstance(self.k, numbers.Integral) else float(self.k)
            )
        if self.window is not None and self.min_runs > self.window:
            raise ValueError(
                f"`min_runs=` ({self.min_runs}) can't be more than `window=` ({self.window}), "
                "since only the last `window=` runs are used."
            )

    @property
    def _k(self) -> int | float:
        # The `k=` value used (the method's default if it wasn't given)
        return _DEFAULT_K[self.method] if self.k is None else self.k

    def _args(self, quote: str) -> str:
        # The arguments that differ from the defaults, as code
        args = []
        if self.window != 30:
            args.append(f"window={self.window}")
        if self.method != "mad":
            args.append(f"method={quote}{self.method}{quote}")
        if self.k is not None:
            args.append(f"k={self.k!r}")
        if self.min_runs != 5:
            args.append(f"min_runs={self.min_runs}")
        return ", ".join(args)


def baseline(
    stat: Literal["last", "mean", "median", "min", "max"] = "last",
    window: int | None = None,
    min_runs: int = 1,
) -> Baseline:
    """
    Use a value from earlier runs of the validation as the expected value of a step.

    A step that measures something about the table (its row count, its column count, the fraction
    of Null values in a column, or the sum, average, or standard deviation of a column) usually
    compares the measure with a fixed value. With `baseline()` in place of that value, the step
    compares the measure with what it was in earlier runs instead: "the row count is within 10% of
    the last run's", or "the sum of `amount` is within 20% of the median of the last 7 runs".

    The earlier runs are given to the validation with `Validate(history=)`, as a directory (or a
    glob pattern, or a list of paths) of results files written by
    [`write_results()`](`pointblank.write_results`), or as a
    [`MultiValidate`](`pointblank.MultiValidate`) object. At interrogation, the baseline is
    resolved to a number from the runs of the same table (the same `tbl_name=`) that ended before
    this run started, and the step then runs as if that number had been given: `tol=` and the
    comparison apply as they always do. So `col_sum_ge(columns="amount", value=pb.baseline(),
    tol=0.05)` checks that the sum didn't fall more than 5% below that of the last run.

    `baseline()` can be used in these places:

    - `count=` of [`row_count_match()`](`pointblank.Validate.row_count_match`) and
      [`col_count_match()`](`pointblank.Validate.col_count_match`)
    - `p=` of [`col_pct_null()`](`pointblank.Validate.col_pct_null`)
    - `value=` of the aggregate methods, like
      [`col_sum_eq()`](`pointblank.Validate.col_sum_eq`),
      [`col_avg_gt()`](`pointblank.Validate.col_avg_gt`), and
      [`col_sd_le()`](`pointblank.Validate.col_sd_le`)

    Parameters
    ----------
    stat
        How the earlier values of the measure are summarized: `"last"` (the default) takes the
        value of the latest run, and `"mean"`, `"median"`, `"min"`, and `"max"` take the mean,
        median, lowest, or highest value of the runs in the window.
    window
        The number of earlier runs to use: the last `window=` runs that have the measure. The
        default, `None`, uses all of them. This has no effect with `stat="last"`.
    min_runs
        The number of earlier runs needed for a baseline. With fewer runs than this (as on the
        first run of a new validation), there's no baseline to compare with, so the step passes
        and the report has a note saying so. The default is `1`.

    Returns
    -------
    Baseline
        A marker for the expected value, which is resolved when the validation is interrogated.

    Finding the Earlier Values
    --------------------------
    The values of a measure are found in the earlier runs by a key made from what is measured:
    the measure (e.g., the row count, or the sum), the column, and the step's `pre=` and segment.
    The value being compared with, the tolerance, and the comparison aren't part of the key, so
    the history of a measure isn't lost when the check around it changes. A `row_count_match()`
    step with `count=1000` in earlier runs and `count=pb.baseline()` now shares the history of the
    row count, and `col_sum_eq()` and `col_sum_ge()` steps on the same column share the history
    of the sum.

    Runs that don't have the measure aren't counted: those without a step for it, those whose step
    couldn't be evaluated, and those written by versions of Pointblank before measures were kept
    in results files. A step that uses a baseline raises an error at interrogation if the
    validation has no `tbl_name=` or no `history=`, since the earlier runs couldn't be found
    without them.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's say that an `orders` table is validated every day. Here are three days of runs, each
    checking the table's row count against a fixed value:

    ```{python}
    import pointblank as pb
    import polars as pl


    def orders_on(n_rows):
        return pl.DataFrame({"amount": [20.0] * n_rows})


    runs = [
        pb.Validate(data=orders_on(n), tbl_name="orders").row_count_match(count=100).interrogate()
        for n in [98, 104, 101]
    ]

    history = pb.MultiValidate(*runs)
    ```

    Today's table has 82 rows. Rather than a fixed count, the step can compare the row count with
    that of the last run, allowing 10% either way:

    ```{python}
    validation = (
        pb.Validate(data=orders_on(82), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline(), tol=0.1)
        .interrogate()
    )

    validation
    ```

    The last run had 101 rows, which is the expected value shown in the report, and 82 rows is
    more than 10% fewer, so the step fails. The note below the table says where the baseline came
    from.

    A baseline can also summarize several runs. Here, the sum of `amount` is compared with the
    median of the last three runs, which is steadier than the value of any one of them:

    ```{python}
    validation = (
        pb.Validate(data=orders_on(82), tbl_name="orders", history=history)
        .col_sum_eq(columns="amount", value=pb.baseline(stat="median", window=3), tol=0.2)
        .interrogate()
    )

    validation
    ```

    None of the earlier runs had a step for the sum of `amount`, so there's no baseline yet. The
    step passes, with a note saying so, and the sum it measured becomes part of the history once
    this run's results are kept (with `write_results()`, in a directory that's given to
    `history=` next time).

    See Also
    --------
    Validate : The `history=` argument, which gives the earlier runs.
    write_results : Keep the results of a run for later runs to compare with.
    ref : Compare with a column of reference data instead.
    """
    return Baseline(stat=stat, window=window, min_runs=min_runs)


def anomaly(
    window: int | None = 30,
    method: Literal["mad", "iqr", "zscore"] = "mad",
    k: float | None = None,
    min_runs: int = 5,
) -> Anomaly:
    """
    Check that a measure of the table is in the normal range of its values in earlier runs.

    A step that measures something about the table (its row count, its column count, the fraction
    of Null values in a column, or the sum, average, or standard deviation of a column) usually
    compares the measure with a fixed value. With `anomaly()` in place of that value, the step
    checks that the measure isn't unusual for the earlier runs of the validation instead: the
    range of normal values is found from the measure's values in the last `window=` runs, and the
    step fails if the measure is outside of it. So `row_count_match(count=pb.anomaly())` flags a
    day whose row count is far from those of the last 30 runs, without saying in advance what a
    normal row count is.

    The earlier runs are given to the validation with `Validate(history=)`, as with
    [`baseline()`](`pointblank.baseline`). Where `baseline()` gives a single value that's then
    compared with a tolerance, `anomaly()` gives a range that's found from the spread of the
    earlier values, so it takes no `tol=`. It can be used in these places:

    - `count=` of [`row_count_match()`](`pointblank.Validate.row_count_match`) and
      [`col_count_match()`](`pointblank.Validate.col_count_match`)
    - `p=` of [`col_pct_null()`](`pointblank.Validate.col_pct_null`)
    - `value=` of the aggregate methods that check for equality:
      [`col_sum_eq()`](`pointblank.Validate.col_sum_eq`),
      [`col_avg_eq()`](`pointblank.Validate.col_avg_eq`), and
      [`col_sd_eq()`](`pointblank.Validate.col_sd_eq`)

    Parameters
    ----------
    window
        The number of earlier runs to find the normal range from: the last `window=` runs that
        have the measure. The default is `30`, and `None` uses all of them.
    method
        How the normal range is found from the earlier values (see *The Normal Range* below):
        `"mad"` (the default) is the median plus or minus `k=` scaled median absolute deviations,
        `"iqr"` is the quartiles widened by `k=` interquartile ranges, and `"zscore"` is the mean
        plus or minus `k=` standard deviations.
    k
        How wide the normal range is, in units of the method's spread. The default, `None`, is `3`
        for `"mad"` and `"zscore"` and `1.5` for `"iqr"` (the usual choices for each). A larger
        `k=` flags fewer values.
    min_runs
        The number of earlier runs needed for a normal range. With fewer runs than this (as in the
        first days of a new validation), the step passes and the report has a note saying so. The
        default is `5`, since a spread can't be found from only one or two values.

    Returns
    -------
    Anomaly
        A marker for the expected range, which is resolved when the validation is interrogated.

    The Normal Range
    ----------------
    The three methods are simple estimators, so that it's always possible to say why a value was
    flagged:

    - `"mad"`: the median of the earlier values, plus or minus `k=` times their median absolute
      deviation (MAD, the median of the distances from the median), scaled by 1.4826 so that it
      estimates the standard deviation of normally distributed values. The median and the MAD
      aren't moved much by a few unusual values among the earlier runs, so this is a good default.
    - `"iqr"`: from the first quartile minus `k=` interquartile ranges (IQR, the third quartile
      minus the first) to the third quartile plus `k=` IQRs. These are the fences of a box plot,
      and they are robust to unusual values as well.
    - `"zscore"`: the mean of the earlier values, plus or minus `k=` standard deviations. The mean
      and the standard deviation are moved by unusual values, so an earlier drop widens the range.

    The range is limited to the values the measure can take: counts and standard deviations aren't
    below 0, a fraction of Null values is between 0 and 1, and a range of counts is narrowed to
    whole numbers. When most of the earlier values are the same, the spread is 0 with `"mad"` and
    `"iqr"`, and the range is that value.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's say that an `orders` table is validated every day. Here are ten days of runs, each
    recording the table's row count:

    ```{python}
    import pointblank as pb
    import polars as pl


    def orders_on(n_rows):
        return pl.DataFrame({"amount": [20.0] * n_rows})


    runs = [
        pb.Validate(data=orders_on(n), tbl_name="orders").row_count_match(count=100).interrogate()
        for n in [98, 104, 101, 99, 103, 100, 97, 102, 105, 100]
    ]

    history = pb.MultiValidate(*runs)
    ```

    Today's table has 82 rows. The step checks that the row count is in the normal range of the
    earlier runs:

    ```{python}
    validation = (
        pb.Validate(data=orders_on(82), tbl_name="orders", history=history)
        .row_count_match(count=pb.anomaly())
        .interrogate()
    )

    validation
    ```

    The VALUES column shows the normal range, found from the median and the MAD of the ten earlier
    row counts, and 82 rows is well below it, so the step fails. The note below the table says how
    the range was found. With `method="iqr"` or `method="zscore"`, and with a different `k=`, the
    range is found in another way or made wider or narrower.

    See Also
    --------
    baseline : Compare with a single value from earlier runs, with a tolerance.
    Validate : The `history=` argument, which gives the earlier runs.
    write_results : Keep the results of a run for later runs to compare with.
    """
    return Anomaly(window=window, method=method, k=k, min_runs=min_runs)


def _baseline_arg(assertion_type: str | None) -> str | None:
    """Get the argument that can take a baseline in a step of a method (or `None`)."""
    if assertion_type is None:
        return None
    if assertion_type in _BASELINE_ARGS:
        return _BASELINE_ARGS[assertion_type]
    if is_valid_agg(assertion_type):
        return "value"
    return None


def _baseline_marker(step: _ValidationInfo) -> Baseline | Anomaly | None:
    """
    Get the `baseline()` or `anomaly()` marker of a step (a `_ValidationInfo` object), or `None`.
    """
    return _values_marker(step.assertion_type, step.values)


def _values_marker(assertion_type: str | None, values: Any) -> Baseline | Anomaly | None:
    """Get the `baseline()` or `anomaly()` marker in the `values` of a step, or `None`."""
    arg = _baseline_arg(assertion_type)
    if arg is None or not isinstance(values, dict):
        return None
    marker = values.get(arg)
    return marker if isinstance(marker, (Baseline, Anomaly)) else None


def _check_anomaly_step(method_name: str, tol: Any = 0, inverse: bool = False) -> None:
    """
    Check the arguments of a step whose expected value is an `anomaly()`: the range takes no
    tolerance, and it's only for checks of equality (a range has no single value to be greater or
    less than).
    """
    if is_valid_agg(method_name) and not method_name.endswith("_eq"):
        raise ValueError(
            f"`anomaly()` can't be the `value=` of {method_name}(), since a normal range has no "
            "single value to compare with. Use it with the `_eq` method (e.g., "
            f"{method_name.rsplit('_', 1)[0]}_eq()), or use `baseline()` for a comparison with "
            "a value from earlier runs."
        )
    if tol is not None and tol != 0 and tol != (0, 0):
        raise ValueError(
            f"`tol=` can't be used with `anomaly()` in {method_name}(), since the width of the "
            "normal range is set by `anomaly(k=)`."
        )
    if inverse:
        raise ValueError(f"`inverse=True` can't be used with `anomaly()` in {method_name}().")


def _check_history(history: Any) -> None:
    """Check the `history=` value of a `Validate` object."""
    from pointblank.multivalidate import MultiValidate

    if history is None or isinstance(history, (str, Path, MultiValidate)):
        return
    if isinstance(history, (list, tuple)) and all(
        isinstance(item, (str, Path)) for item in history
    ):
        return
    raise TypeError(
        "`history=` must be a path to a directory of results files, a glob pattern, a list of "
        "paths to results files, or a `MultiValidate` object, not a "
        f"{type(history).__name__}."
    )


def _history_runs(history: Any) -> list[Validate]:
    """
    Get the runs of a `history=` value: the runs of a `MultiValidate` object, or the results files
    in a directory, matched by a glob pattern, or given as paths.

    A directory that doesn't exist, or a pattern that matches nothing, gives no runs (so that the
    first run of a validation can write its results to the directory its history is read from),
    but a path to a file must exist. Only results files are read, never the pickles of
    `write_file()`, since reading a pickle can run code that's in it. The files of a directory or
    a pattern that aren't results files (or can't be read) are skipped with a warning, and a run
    that's in several files is read once (see `_read_runs()`).
    """
    from pointblank._results_file import _read_runs
    from pointblank.multivalidate import MultiValidate

    if isinstance(history, MultiValidate):
        return list(history)

    paths: list[Path] = []
    named: set[Path] = set()
    for item in history if isinstance(history, (list, tuple)) else [history]:
        path = Path(item)
        if path.is_dir():
            paths.extend(sorted(path.glob("*.json")))
        elif any(char in str(item) for char in "*?["):
            paths.extend(Path(file) for file in sorted(glob.glob(str(item))))
        elif path.suffix:
            if not path.exists():
                raise FileNotFoundError(
                    f"The results file {str(item)!r} of `history=` was not found."
                )
            paths.append(path)
            named.add(path)
        # A path without an extension is a directory that doesn't exist yet

    for path in paths:
        if path.suffix.lower() == ".pkl":
            raise ValueError(
                f"{path} is a file of `write_file()` (a Python pickle), and `history=` only reads "
                "results files (.json), since reading a pickle can run code that's in it. Save "
                "the results with `write_results()` instead, or, for pickles you trust, give "
                "`history=` a `MultiValidate` object made with `MultiValidate.from_files()`."
            )
        if path.suffix.lower() != ".json":
            raise ValueError(
                f"{path} isn't a results file (.json). `history=` reads the files written by "
                "`write_results()`."
            )

    return _read_runs(paths, named=named)


def _earlier_runs(
    runs: list[Validate], tbl_name: str, before: datetime.datetime, current: Validate
) -> list[Validate]:
    """
    Get the earlier runs of a table, oldest first: those of the table that ended before the time
    `before` (the start of the current run, which is never one of them).
    """
    from pointblank.multivalidate import _run_time

    if before.tzinfo is None:
        before = before.replace(tzinfo=datetime.timezone.utc)  # pragma: no cover

    earlier = [
        run
        for run in runs
        if run is not current
        and run.tbl_name == tbl_name
        and run.time_end is not None
        and _run_time(run) < before
    ]
    earlier.sort(key=_run_time)
    return earlier


def _measure_history(
    runs: list[Validate], tbl_name: str, before: datetime.datetime, current: Validate
) -> dict[str, list[dict[str, Any]]]:
    """
    Get the values of the measures in the earlier runs of a table, oldest first, by measure key.

    The runs used are those of the table that ended before the time `before` (the start of the
    current run, which is never one of them). For each run, the first step with a measure key is
    taken as the measure's value (two steps with the same key measured the same thing).
    """
    from pointblank.multivalidate import _run_time

    history: dict[str, list[dict[str, Any]]] = {}
    for run in _earlier_runs(runs, tbl_name=tbl_name, before=before, current=current):
        run_id = (getattr(run, "_results_file", None) or {}).get("run_id")
        seen: set[str] = set()
        for step in run.validation_info:
            key = getattr(step, "measure_key", None)
            measure = getattr(step, "measure", None)
            if key is None or key in seen or measure is None or isinstance(measure, bool):
                continue
            seen.add(key)
            history.setdefault(key, []).append(
                {
                    "run_id": run_id,
                    "time_end": _run_time(run).isoformat(),
                    "measure": measure,
                }
            )
    return history


def _failure_history(runs: list[Validate]) -> dict[str, list[dict[str, Any]]]:
    """
    Get the failing fractions of the steps in earlier runs (as given by `_earlier_runs()`), oldest
    first, by step key.

    A run's step is counted only if it was evaluated and had test units. For each run, the first
    step with a step key is taken (two steps with the same key checked the same thing).
    """
    from pointblank.multivalidate import _run_time

    history: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        run_id = (getattr(run, "_results_file", None) or {}).get("run_id")
        seen: set[str] = set()
        for step in run.validation_info:
            key = getattr(step, "sha1", None)
            f_failed = getattr(step, "f_failed", None)
            if (
                key is None
                or key in seen
                or step.eval_error
                or step.active is False
                or not step.n
                or f_failed is None
                or isinstance(f_failed, bool)
            ):
                continue
            seen.add(key)
            history.setdefault(key, []).append(
                {
                    "run_id": run_id,
                    "time_end": _run_time(run).isoformat(),
                    "f_failed": float(f_failed),
                }
            )
    return history


def _baseline_stat(stat: str, values: list[int | float]) -> int | float:
    if stat == "last":
        return values[-1]
    if stat == "mean":
        return statistics.mean(values)
    if stat == "median":
        return statistics.median(values)
    if stat == "min":
        return min(values)
    return max(values)


def _method_stats(method: str, values: list[int | float]) -> dict[str, float]:
    """
    Get the statistics that a method of `anomaly()` finds its normal range from (see
    `_range_from_stats()`), from a list of values.
    """
    if method == "mad":
        center = statistics.median(values)
        return {"center": center, "mad": statistics.median([abs(v - center) for v in values])}
    if method == "iqr":
        if len(values) > 1:
            q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
        else:
            q1 = q3 = values[0]
        return {"center": statistics.median(values), "q1": q1, "q3": q3}
    if method == "range":
        return {"center": statistics.mean(values), "min": min(values), "max": max(values)}
    return {
        "center": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0,
    }


def _range_from_stats(
    method: str, k: int | float, stats: dict[str, Any]
) -> tuple[float, float, float]:
    """
    Get the center and the bounds of a normal range from the statistics of a method: the median
    and the median absolute deviation (`"mad"`), the median and the quartiles (`"iqr"`), the mean
    and the sample standard deviation (`"zscore"`), or the mean, the minimum, and the maximum
    (`"range"`, of `col_vals_within_runs()`). The statistics can be found in Python or as
    aggregates on the backend of a table, so that every check that uses them draws the same range.
    A spread of 0 gives a range of just the center (or of the minimum to the maximum).
    """
    center = stats["center"]
    if method == "mad":
        spread = k * _MAD_SCALE * stats["mad"]
        return center, center - spread, center + spread
    if method == "iqr":
        q1, q3 = stats["q1"], stats["q3"]
        iqr = q3 - q1
        return center, q1 - k * iqr, q3 + k * iqr
    if method == "range":
        low, high = stats["min"], stats["max"]
        width = high - low
        return center, low - k * width, high + k * width
    sd = stats["sd"] or 0
    return center, center - k * sd, center + k * sd


def _anomaly_range(
    method: str, k: int | float, values: list[int | float]
) -> tuple[float, float, float]:
    """
    Get the center and the bounds of the normal range of a measure from its earlier values, by one
    of the methods of `anomaly()`.
    """
    return _range_from_stats(method, k, _method_stats(method, values))


def _rolling_ranges(
    method: str, k: int | float, values: list[float | None], window: int
) -> list[tuple[float, float] | None]:
    """
    Get the bounds of the normal range of each value from the `window` non-missing values before
    it (`None` for a missing value, or for one with fewer than `window` values before it). The
    value itself isn't in its window, so a lone spike can't widen the range that should catch it;
    nor is an infinite value in the window of any value after it.
    """
    recent: deque[float] = deque(maxlen=window)
    out: list[tuple[float, float] | None] = []
    for value in values:
        if value is None:
            out.append(None)
            continue
        if len(recent) == window:
            _, lower, upper = _anomaly_range(method, k, list(recent))
            out.append((lower, upper))
        else:
            out.append(None)
        if math.isfinite(value):
            recent.append(value)
    return out


def _measure_range(
    assertion_type: str, center: float, lower: float, upper: float
) -> tuple[float, float]:
    """
    Limit the normal range of a measure to the values the measure can take: counts and standard
    deviations aren't negative, a fraction of nulls is at most 1, and counts are whole numbers.
    """
    if assertion_type in ("row_count_match", "col_count_match", "col_pct_null") or (
        is_valid_agg(assertion_type) and assertion_type.startswith("col_sd_")
    ):
        lower = max(lower, 0)
    if assertion_type == "col_pct_null":
        upper = min(upper, 1)
    if assertion_type in ("row_count_match", "col_count_match"):
        # Only whole counts are in the range (if none is, the count nearest the center is)
        lower, upper = math.ceil(lower - 1e-9), math.floor(upper + 1e-9)
        if lower > upper:
            lower = upper = int(round(center))
    return lower, upper


def _step_trend(step: _ValidationInfo) -> Any:
    """Get the `trend()` of the thresholds of a step (a `_ValidationInfo` object), or `None`."""
    from pointblank.thresholds import Thresholds

    thresholds = step.thresholds
    return thresholds._trend() if isinstance(thresholds, Thresholds) else None


def _resolve_history(validation: Validate) -> None:
    """
    Resolve what the steps of an interrogation take from the validation's `history=` (which is read
    here, and only if a step needs it): the baseline (or the normal range) of every step that uses
    one, set as the step's `baseline`, and the usual failing fraction of every step whose
    thresholds have a `trend()`, set as the step's `trend`. The steps must already have their step
    keys and measure keys.
    """
    steps = [
        (step, marker)
        for step in validation.validation_info
        if (marker := _baseline_marker(step)) is not None
    ]
    trend_steps = [
        (step, spec)
        for step in validation.validation_info
        if (spec := _step_trend(step)) is not None
    ]
    if not steps and not trend_steps:
        return

    name = f"`{steps[0][1]._name}()`" if steps else "a `trend()` in its thresholds"
    if validation.tbl_name is None:
        raise ValueError(
            f"A step that uses {name} needs the validation to have a `tbl_name=`, since the "
            "earlier runs of the table are found by its name."
        )
    history = getattr(validation, "history", None)
    if history is None:
        raise ValueError(
            f"A step that uses {name} needs the earlier runs of the validation, given with "
            "`Validate(history=)` (a directory of results files written by `write_results()`, "
            "or a `MultiValidate` object)."
        )

    time_start = validation.time_start or datetime.datetime.now(datetime.timezone.utc)
    earlier = _earlier_runs(
        _history_runs(history),
        tbl_name=validation.tbl_name,
        before=time_start,
        current=validation,
    )
    measures = (
        _measure_history(
            earlier, tbl_name=validation.tbl_name, before=time_start, current=validation
        )
        if steps
        else {}
    )

    if trend_steps:
        failures = _failure_history(earlier)
        for step, spec in trend_steps:
            # A step that can't be identified across runs has no history to compare with
            entries = failures.get(step.sha1, []) if step.sha1 is not None else []
            if spec.window is not None:
                entries = entries[-spec.window :]
            found = len(entries)
            if spec.stat == "last":
                entries = entries[-1:]
            value = None
            if entries and found >= spec.min_runs:
                value = _baseline_stat(spec.stat, [entry["f_failed"] for entry in entries])
            step.trend = {
                "value": value,
                "stat": spec.stat,
                "window": spec.window,
                "min_runs": spec.min_runs,
                "n_found": found,
                "runs": entries,
                "reached": [],
            }

    for step, marker in steps:
        if step.measure_key is None:
            i = validation.validation_info.index(step) + 1
            raise ValueError(
                f"The `{marker._name}()` of step {i} can't be resolved, since what the step "
                "measures can't be identified across runs (its `pre=` or `columns=` value can't "
                "be described in full)."
            )
        entries = measures.get(step.measure_key, [])
        if marker.window is not None:
            entries = entries[-marker.window :]
        found = len(entries)

        if isinstance(marker, Anomaly):
            center = lower = upper = None
            if entries and found >= marker.min_runs:
                values = [entry["measure"] for entry in entries]
                center, lower, upper = _anomaly_range(marker.method, marker._k, values)
                lower, upper = _measure_range(cast(str, step.assertion_type), center, lower, upper)
            step.baseline = {
                "value": center,
                "lower": lower,
                "upper": upper,
                "method": marker.method,
                "k": marker._k,
                "window": marker.window,
                "min_runs": marker.min_runs,
                "n_found": found,
                "runs": entries,
            }
            continue

        marker = cast(Baseline, marker)
        if marker.stat == "last":
            entries = entries[-1:]

        value = None
        if entries and found >= marker.min_runs:
            value = _baseline_stat(marker.stat, [entry["measure"] for entry in entries])

        step.baseline = {
            "value": value,
            "stat": marker.stat,
            "window": marker.window,
            "min_runs": marker.min_runs,
            "n_found": found,
            "runs": entries,
        }


def _trend_levels_reached(spec: Any, f_failed: float, usual: float) -> list[str]:
    """
    Get the threshold levels that a step's failing fraction reached by rising from its usual
    fraction in earlier runs: those whose rise in the `trend()` is at most the step's rise.
    """
    # A little leeway, so that a rise of exactly the level's amount isn't lost to rounding (e.g.,
    # 0.03 - 0.01 is less than 0.02 as floats)
    rise = f_failed - usual + 1e-12
    return [
        level
        for level in ("warning", "error", "critical")
        if getattr(spec, level) is not None and rise >= getattr(spec, level)
    ]


def _with_baseline(assertion_type: str, values: dict[str, Any], resolved: Any) -> dict[str, Any]:
    """
    Get the `values` of a step with its baseline marker replaced by the resolved value, so that
    the step is checked as if that value had been given.
    """
    from pointblank._utils import _derive_bounds

    values = copy.copy(values)
    if assertion_type == "row_count_match":
        count = int(round(resolved))
        values["count"] = count
        values["abs_tol_bounds"] = _derive_bounds(ref=count, tol=values.get("tol", 0))
    elif assertion_type == "col_count_match":
        values["count"] = int(round(resolved))
    elif assertion_type == "col_pct_null":
        values["p"] = resolved
    else:
        values["value"] = resolved
    return values


def _in_range(measure: int | float, lower: int | float, upper: int | float) -> bool:
    """Check that a measure is in a normal range (with a little slack for the rounding of floats)."""
    slack = 1e-9 * max(1.0, abs(lower), abs(upper))
    return lower - slack <= measure <= upper + slack
