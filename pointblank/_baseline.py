"""
Compare what a step measures in the table with its values in earlier runs of the validation.
"""

from __future__ import annotations

import copy
import datetime
import glob
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pointblank._agg import is_valid_agg

if TYPE_CHECKING:
    from pointblank.validate import Validate, _ValidationInfo

__all__ = ["Baseline", "baseline"]

# The statistics a baseline can take of the earlier values of a measure
_STATS = ("last", "mean", "median", "min", "max")

# The methods whose expected value can be a baseline, and the argument that takes it
_BASELINE_ARGS = {"row_count_match": "count", "col_count_match": "count", "col_pct_null": "p"}


@dataclass(frozen=True, repr=False)
class Baseline:
    """
    A marker for an expected value that's found in the history of the validation.

    This is made by [`baseline()`](`pointblank.baseline`) and resolved to a number when the
    validation is interrogated (see `Validate(history=)`).
    """

    stat: Literal["last", "mean", "median", "min", "max"] = "last"
    window: int | None = None
    min_runs: int = 1

    def __post_init__(self) -> None:
        if self.stat not in _STATS:
            raise ValueError(
                f"`stat=` must be one of {', '.join(repr(s) for s in _STATS)}, not {self.stat!r}."
            )
        for name in ("window", "min_runs"):
            value = getattr(self, name)
            if value is None and name == "window":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"`{name}=` must be a positive integer, not {value!r}.")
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

    def __repr__(self) -> str:
        return f"baseline({self._args(quote=chr(39))})"

    def _to_code(self) -> str:
        return f"pb.baseline({self._args(quote=chr(34))})"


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


def _baseline_arg(assertion_type: str | None) -> str | None:
    """Get the argument that can take a baseline in a step of a method (or `None`)."""
    if assertion_type is None:
        return None
    if assertion_type in _BASELINE_ARGS:
        return _BASELINE_ARGS[assertion_type]
    if is_valid_agg(assertion_type):
        return "value"
    return None


def _baseline_marker(step: _ValidationInfo) -> Baseline | None:
    """Get the baseline marker of a step (a `_ValidationInfo` object), or `None`."""
    arg = _baseline_arg(step.assertion_type)
    values = step.values
    if arg is None or not isinstance(values, dict):
        return None
    marker = values.get(arg)
    return marker if isinstance(marker, Baseline) else None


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
    `write_file()`, since reading a pickle can run code that's in it.
    """
    from pointblank.multivalidate import MultiValidate
    from pointblank.validate import read_results

    if isinstance(history, MultiValidate):
        return list(history)

    paths: list[Path] = []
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

    return [read_results(path) for path in paths]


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

    history: dict[str, list[dict[str, Any]]] = {}
    for run in earlier:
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


def _resolve_baselines(validation: Validate) -> None:
    """
    Find the baseline of every step of an interrogation that uses one, from the validation's
    `history=` (read here, and only if a step uses a baseline), and set it as the step's
    `baseline`. The steps must already have their measure keys.
    """
    steps = [
        (step, marker)
        for step in validation.validation_info
        if (marker := _baseline_marker(step)) is not None
    ]
    if not steps:
        return

    if validation.tbl_name is None:
        raise ValueError(
            "A step that uses `baseline()` needs the validation to have a `tbl_name=`, since the "
            "earlier runs of the table are found by its name."
        )
    history = getattr(validation, "history", None)
    if history is None:
        raise ValueError(
            "A step that uses `baseline()` needs the earlier runs of the validation, given with "
            "`Validate(history=)` (a directory of results files written by `write_results()`, "
            "or a `MultiValidate` object)."
        )

    time_start = validation.time_start or datetime.datetime.now(datetime.timezone.utc)
    measures = _measure_history(
        _history_runs(history),
        tbl_name=validation.tbl_name,
        before=time_start,
        current=validation,
    )

    for step, marker in steps:
        if step.measure_key is None:
            i = validation.validation_info.index(step) + 1
            raise ValueError(
                f"The `baseline()` of step {i} can't be resolved, since what the step measures "
                "can't be identified across runs (its `pre=` or `columns=` value can't be "
                "described in full)."
            )
        entries = measures.get(step.measure_key, [])
        if marker.window is not None:
            entries = entries[-marker.window :]
        found = len(entries)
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
