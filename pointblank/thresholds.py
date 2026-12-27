from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, cast

__all__ = ["Thresholds", "Trend", "trend", "Actions", "FinalActions"]

_LEVELS = ("warning", "error", "critical")

# The statistics a trend can take of the earlier failing fractions of a step (as for `baseline()`)
_TREND_STATS = ("last", "mean", "median", "min", "max")

# The defaults of the arguments of `trend()` other than the rises
_TREND_DEFAULTS: dict[str, Any] = {"stat": "median", "window": 7, "min_runs": 3}


@dataclass(frozen=True, repr=False)
class Trend:
    """
    The rises in a step's failing fraction that reach each threshold level.

    This is made by [`trend()`](`pointblank.trend`) and given to
    [`Thresholds`](`pointblank.Thresholds`) as its `trend=`.
    """

    warning: float | None = None
    error: float | None = None
    critical: float | None = None
    stat: Literal["last", "mean", "median", "min", "max"] = "median"
    window: int | None = 7
    min_runs: int = 3

    def __post_init__(self) -> None:
        for level in _LEVELS:
            rise = getattr(self, level)
            if rise is None:
                continue
            if (
                isinstance(rise, bool)
                or not isinstance(rise, numbers.Real)
                or not math.isfinite(rise)
                or not 0 < float(rise) <= 1
            ):
                raise ValueError(
                    f"`{level}=` must be a rise in the fraction of failing test units, a number "
                    f"greater than 0 and at most 1 (e.g., 0.02 for 2 percentage points), not "
                    f"{rise!r}."
                )
            # Keep the rise as a plain float (e.g., not a NumPy float), so that it renders as code
            object.__setattr__(self, level, float(rise))
        if all(getattr(self, level) is None for level in _LEVELS):
            raise ValueError(
                "`trend()` needs a rise for at least one level (`warning=`, `error=`, or "
                "`critical=`)."
            )
        if self.stat not in _TREND_STATS:
            raise ValueError(
                f"`stat=` must be one of {', '.join(repr(s) for s in _TREND_STATS)}, not "
                f"{self.stat!r}."
            )
        for name, optional in (("window", True), ("min_runs", False)):
            value = getattr(self, name)
            if value is None and optional:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"`{name}=` must be a positive integer, not {value!r}.")
        if self.window is not None and self.min_runs > self.window:
            raise ValueError(
                f"`min_runs=` ({self.min_runs}) can't be more than `window=` ({self.window}), "
                "since only the last `window=` runs are used."
            )

    def _as_dict(self) -> dict[str, Any]:
        # The rises that are set and the other arguments that differ from the defaults (as in a
        # YAML configuration)
        args: dict[str, Any] = {
            level: getattr(self, level) for level in _LEVELS if getattr(self, level) is not None
        }
        for name, default in _TREND_DEFAULTS.items():
            if getattr(self, name) != default:
                args[name] = getattr(self, name)
        return args

    def _args(self, quote: str) -> str:
        return ", ".join(
            f"{name}={quote}{value}{quote}" if isinstance(value, str) else f"{name}={value!r}"
            for name, value in self._as_dict().items()
        )

    def __repr__(self) -> str:
        return f"trend({self._args(quote=chr(39))})"

    def _to_code(self) -> str:
        return f"pb.trend({self._args(quote=chr(34))})"


def _trend_from_dict(value: dict[str, Any]) -> Trend:
    # A `Trend` from a dict of the arguments of `trend()` (e.g., from a YAML configuration)
    invalid = set(value) - {*_LEVELS, *_TREND_DEFAULTS}
    if invalid:
        raise ValueError(
            f"Invalid keys in the trend dictionary: {', '.join(sorted(map(str, invalid)))}. The "
            "keys are the arguments of `trend()`: `warning`, `error`, `critical`, `stat`, "
            "`window`, and `min_runs`."
        )
    return Trend(**value)


def trend(
    warning: float | None = None,
    error: float | None = None,
    critical: float | None = None,
    stat: Literal["last", "mean", "median", "min", "max"] = "median",
    window: int | None = 7,
    min_runs: int = 3,
) -> Trend:
    """
    Reach a threshold level when a step's failure rate rises above its usual rate.

    The levels of [`Thresholds`](`pointblank.Thresholds`) are fixed: a step reaches the warning
    level when, say, 5% of its test units fail. A step that usually has 1% failing and suddenly
    has 4% stays below that, although something has clearly changed. With `trend()` as the
    `trend=` of the thresholds, a step also reaches a level when its fraction of failing test units
    rose by a set amount from what it was in earlier runs of the validation. So
    `pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02))` gives a warning when 5% or more of
    the test units fail, or when the fraction failing is 2 percentage points (or more) above its
    median in the last 7 runs.

    The earlier runs are given to the validation with `Validate(history=)`, as for
    [`baseline()`](`pointblank.baseline`): a directory (or a glob pattern, or a list of paths) of
    results files written by [`write_results()`](`pointblank.write_results`), or a
    [`MultiValidate`](`pointblank.MultiValidate`) object. The runs used are those of the same
    table (the same `tbl_name=`) that ended before this run started.

    Parameters
    ----------
    warning
        The rise in the fraction of failing test units that reaches the 'warning' level, as a
        number greater than 0 and at most 1 (`0.02` is a rise of 2 percentage points). The default,
        `None`, is no rise for the level (its fixed threshold still applies).
    error
        The rise that reaches the 'error' level.
    critical
        The rise that reaches the 'critical' level.
    stat
        How the failing fractions of the step in the earlier runs are summarized into the usual
        rate: `"median"` (the default), `"mean"`, `"min"`, `"max"`, or `"last"` (the fraction of
        the latest run).
    window
        The number of earlier runs to use: the last `window=` runs that have the step. The default
        is `7`, and `None` uses all of them. This has no effect with `stat="last"`.
    min_runs
        The number of earlier runs needed for a usual rate. With fewer runs than this (as in the
        first days of a new validation), only the fixed thresholds apply. The default is `3`.

    Returns
    -------
    Trend
        The rises, for the `trend=` argument of [`Thresholds`](`pointblank.Thresholds`).

    Finding the Earlier Failure Rates
    ---------------------------------
    A step is found in the earlier runs by its step key, which is made from what the step checks
    (its method, columns, values, `pre=`, and segment) and not from its thresholds, actions, or
    brief. Adding a trend to the thresholds of a step, or changing it, keeps the step's history.
    Runs in which the step wasn't evaluated, was inactive, or had no test units aren't counted.

    A trend can be part of the global thresholds of `Validate(thresholds=)`, so that every step
    reaches a level when its failure rate rises, or of the `thresholds=` of a single step. The
    validation needs a `tbl_name=` and a `history=` for the earlier runs to be found, and
    interrogating one without them raises an error.

    When a rise reaches a level, the report has a note on the step with the fraction failing and
    the usual rate it was compared with. The level is reached as with a fixed threshold: actions
    for the level are run, and the level counts in `assert_below_threshold()` and in the reports
    of [`MultiValidate`](`pointblank.MultiValidate`) and `pb report`.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's say that an `orders` table is validated every day, and that about 1% of its rows have
    no email address. Here are a week of runs with the check of the `email` column:

    ```{python}
    import pointblank as pb
    import polars as pl


    def orders_with(n_missing):
        return pl.DataFrame({"email": [None] * n_missing + ["a@example.com"] * (500 - n_missing)})


    runs = [
        pb.Validate(data=orders_with(n), tbl_name="orders")
        .col_vals_not_null(columns="email")
        .interrogate()
        for n in [5, 4, 6, 5, 5, 7, 4]
    ]

    history = pb.MultiValidate(*runs)
    ```

    ```{python}
    #| echo: false
    #| output: false
    # The runs above all ended a moment ago; give them the times of the nightly runs of a week
    import datetime

    for k, run in enumerate(runs):
        run.time_end = datetime.datetime(2026, 11, 23 + k, 2, 0, tzinfo=datetime.timezone.utc)
    ```

    Today, 20 of the 500 rows (4%) have no email address. That's below a fixed warning threshold
    of 5%, but it's a rise of 3 percentage points from the usual rate:

    ```{python}
    validation = (
        pb.Validate(
            data=orders_with(20),
            tbl_name="orders",
            history=history,
            thresholds=pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02)),
        )
        .col_vals_not_null(columns="email")
        .interrogate()
    )

    validation
    ```

    The step reached the warning level, and the note below the table says that the fraction
    failing rose from 1% (the median of the last 7 runs) to 4%. Without the trend, the step would
    have passed below every threshold.

    See Also
    --------
    Thresholds : The fixed thresholds, which take a trend as `trend=`.
    baseline : Compare what a step measures with earlier runs instead.
    Validate : The `history=` argument, which gives the earlier runs.
    """
    return Trend(
        warning=warning,
        error=error,
        critical=critical,
        stat=stat,
        window=window,
        min_runs=min_runs,
    )


@dataclass
class Thresholds:
    """
    Definition of threshold values.

    Thresholds are used to set limits on the number of failing test units at different levels. The
    levels are 'warning', 'error', and 'critical'. These levels correspond to different levels of
    severity when a threshold is reached. The threshold values can be set as absolute counts or as
    fractions of the total number of test units. When a threshold is reached, an action can be taken
    (e.g., displaying a message or calling a function) if there is an associated action defined for
    that level (defined through the [`Actions`](`pointblank.Actions`) class).

    Parameters
    ----------
    warning
        The threshold for the 'warning' level. This can be an absolute count or a fraction of the
        total. Using `True` will set this threshold value to `1`, and `False` (like `None`) sets
        no threshold.
    error
        The threshold for the 'error' level. This can be an absolute count or a fraction of the
        total. Using `True` will set this threshold value to `1`, and `False` (like `None`) sets
        no threshold.
    critical
        The threshold for the 'critical' level. This can be an absolute count or a fraction of the
        total. Using `True` will set this threshold value to `1`, and `False` (like `None`) sets
        no threshold.
    trend
        Rises in the fraction of failing test units that also reach the levels, made with
        [`trend()`](`pointblank.trend`) (or a dictionary of its arguments): a step reaches a level
        when its failing fraction rose by the given amount from the usual rate of its earlier runs
        (see *Thresholds for a Rise in the Failure Rate* below). The default, `None`, uses only the
        fixed thresholds.

    Returns
    -------
    Thresholds
        A `Thresholds` object. This can be used when using the [`Validate`](`pointblank.Validate`)
        class (to set thresholds globally) or when defining validation steps like
        [`col_vals_gt()`](`pointblank.Validate.col_vals_gt`) (so that threshold values are scoped to
        individual validation steps, overriding any global thresholds).

    Thresholds for a Rise in the Failure Rate
    -----------------------------------------
    A fixed threshold is the same on every run, but a step's usual failure rate can be well below
    it, so that a large change goes unnoticed. With `trend=`, a level is also reached when the
    step's fraction of failing test units is at least a set amount above its usual rate in earlier
    runs of the validation (given with `Validate(history=)`):

    ```python
    pb.Thresholds(warning=0.05, error=0.10, trend=pb.trend(warning=0.02, error=0.05))
    ```

    Here, a step reaches the 'warning' level when 5% or more of its test units fail, or when its
    failing fraction is 2 percentage points or more above its median in the last 7 runs; the
    'error' level works the same way with 10% and 5 points. A level can have only a rise (e.g.,
    `pb.Thresholds(trend=pb.trend(warning=0.02))`). See [`trend()`](`pointblank.trend`) for how the
    usual rate is found.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False)
    ```
    In a data validation workflow, you can set thresholds for the number of failing test units at
    different levels. For example, you can set a threshold for the 'warning' level when the number
    of failing test units exceeds 10% of the total number of test units:

    ```{python}
    thresholds_1 = pb.Thresholds(warning=0.1)
    ```

    You can also set thresholds for the 'error' and 'critical' levels:

    ```{python}
    thresholds_2 = pb.Thresholds(warning=0.1, error=0.2, critical=0.05)
    ```

    Thresholds can also be set as absolute counts. Here's an example where the 'warning' level is
    set to `5` failing test units:

    ```{python}
    thresholds_3 = pb.Thresholds(warning=5)
    ```

    The `thresholds` object can be used to set global thresholds for all validation steps. Or, you
    can set thresholds for individual validation steps, which will override the global thresholds.
    Here's a data validation workflow example where we set global thresholds and then override with
    different thresholds at the [`col_vals_gt()`](`pointblank.Validate.col_vals_gt`) step:

    ```{python}
    validation = (
        pb.Validate(
            data=pb.load_dataset(dataset="small_table"),
            label="Example Validation",
            thresholds=pb.Thresholds(warning=0.1, error=0.2, critical=0.3)
        )
        .col_vals_not_null(columns=["c", "d"])
        .col_vals_gt(columns="a", value=3, thresholds=pb.Thresholds(warning=5))
        .interrogate()
    )

    validation
    ```

    As can be seen, the last step ([`col_vals_gt()`](`pointblank.Validate.col_vals_gt`)) has its own
    thresholds, which override the global thresholds set at the beginning of the validation workflow
    (in the [`Validate`](`pointblank.Validate`) class).
    """

    warning: int | float | bool | None = None
    error: int | float | bool | None = None
    critical: int | float | bool | None = None
    trend: Trend | dict | None = None

    warning_fraction: float | None = field(default=None, init=False)
    warning_count: int | None = field(default=None, init=False)
    error_fraction: float | None = field(default=None, init=False)
    error_count: int | None = field(default=None, init=False)
    critical_fraction: float | None = field(default=None, init=False)
    critical_count: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._process_threshold("warning", "warning")
        self._process_threshold("error", "error")
        self._process_threshold("critical", "critical")
        if isinstance(self.trend, dict):
            self.trend = _trend_from_dict(self.trend)
        elif self.trend is not None and not isinstance(self.trend, Trend):
            raise TypeError(
                "`trend=` must be made with `pb.trend()` (or be a dictionary of its arguments), "
                f"not a {type(self.trend).__name__}."
            )

    def _process_threshold(self, attribute_name: str, base_name: str) -> None:
        value = getattr(self, attribute_name)
        if value is False:
            # `False` turns the level off, as `None` does (it isn't a threshold of zero, which every
            # step reaches)
            setattr(self, attribute_name, None)
            return
        if value is not None and (not isinstance(value, numbers.Real) or not math.isfinite(value)):
            raise ValueError(
                f"`{attribute_name}=` must be a count or a fraction of the test units (a number "
                f"of 0 or more), not {value!r}."
            )
        value = cast("float | None", value)
        if value is not None:
            if value == 0:
                setattr(self, f"{base_name}_fraction", 0)
                setattr(self, f"{base_name}_count", 0)
            elif 0 < value < 1:
                setattr(self, f"{base_name}_fraction", value)
            elif value >= 1:
                setattr(self, f"{base_name}_count", round(value))
            elif value < 0:
                raise ValueError(f"Negative values are not allowed for `{attribute_name}`.")

    def __repr__(self) -> str:
        trend = "" if self.trend is None else f", trend={self.trend!r}"
        return (
            f"Thresholds(warning={self.warning}, error={self.error}, critical={self.critical}"
            f"{trend})"
        )

    def _trend(self) -> Trend | None:
        # `__post_init__()` turns a dict `trend=` into a `Trend`
        return cast("Trend | None", self.trend)

    def __str__(self) -> str:
        return self.__repr__()

    def _get_threshold_value(self, level: str) -> float | int | None:
        # The threshold for a given level (warning, error, critical) is either:
        # 1. a fraction
        # 2. an absolute count
        # 3. zero
        # 4. None

        # If the threshold is zero, return 0
        if getattr(self, f"{level}_count") == 0:
            return 0

        # If the threshold is a fraction, return the fraction
        if getattr(self, f"{level}_fraction") is not None:
            return getattr(self, f"{level}_fraction")

        # If the threshold is an absolute count, return the count
        if getattr(self, f"{level}_count") is not None:
            return getattr(self, f"{level}_count")

        # The final case is where the threshold is None, so None is returned
        return None

    def _threshold_result(
        self, fraction_failing: float, test_units: int, level: str
    ) -> bool | None:
        """
        Determine if the number of failing test units is below the threshold.

        Parameters
        ----------
        failing_test_units
            The number of failing test units.
        level
            The threshold level to check.

        Returns
        -------
            `True` when test units pass below the threshold level for failing test units, `False`
            when the opposite. If the threshold is `None` (i.e., no threshold is set), `None` is
            returned.
        """

        threshold_value = self._get_threshold_value(level=level)

        if threshold_value is None:
            return None

        if threshold_value == 0:
            return True

        # The threshold value might be an absolute count, but we need to convert
        # it to a fractional value
        if isinstance(threshold_value, int):
            converted = _convert_abs_count_to_fraction(value=threshold_value, test_units=test_units)
            if converted is None:  # pragma: no cover
                return None
            threshold_value = converted

        return fraction_failing >= threshold_value


def _convert_abs_count_to_fraction(value: int | None, test_units: int) -> float | None:
    # Using a integer value signifying the total number of 'test units' (in the
    # context of a validation), we convert an integer count (absolute) threshold
    # value to a fractional threshold value

    if test_units == 0:
        raise ValueError("The total number of test units must be greater than zero.")

    if test_units < 0:
        raise ValueError("The total number of test units must be a positive integer.")

    if value is None:
        return None

    if value < 0:
        raise ValueError("Negative values are not allowed for threshold counts.")

    if value == 0:
        return 0.0

    return float(round(value) / test_units)


def _normalize_thresholds_creation(
    thresholds: int | float | tuple | dict | Thresholds | None,
) -> Thresholds:
    """
    Normalize the thresholds argument to a Thresholds object.

    Parameters
    ----------
    thresholds
        The value or values to use for the thresholds.

    Returns
    -------
    Thresholds
        The normalized Thresholds object.
    """

    if thresholds is None:
        thresholds = Thresholds()

    elif isinstance(thresholds, (int, float)):
        thresholds = Thresholds(warning=thresholds)

    elif isinstance(thresholds, tuple):
        # The tuple should have 1-3 elements
        if len(thresholds) == 1:
            thresholds = Thresholds(warning=thresholds[0])
        elif len(thresholds) == 2:
            thresholds = Thresholds(warning=thresholds[0], error=thresholds[1])
        elif len(thresholds) == 3:
            thresholds = Thresholds(
                warning=thresholds[0], error=thresholds[1], critical=thresholds[2]
            )
        else:
            raise ValueError("The tuple should have 1-3 elements.")

    elif isinstance(thresholds, dict):
        # The dictionary should have keys for "warning", "error", and "critical"; it can omit
        # any of these keys

        # Check keys for invalid entries and raise a ValueError if any are found
        invalid_keys: set = set(thresholds.keys()) - {"warning", "error", "critical", "trend"}

        if invalid_keys:
            raise ValueError(f"Invalid keys in the thresholds dictionary: {invalid_keys}")

        thresholds = Thresholds(**cast(dict[str, Any], thresholds))

    elif isinstance(thresholds, Thresholds):
        pass

    else:
        raise ValueError("The thresholds argument is not valid.")

    return thresholds


def _threshold_check(failing_test_units: int, threshold: int | None) -> bool:
    """
    Determine if the number of failing test units is below the threshold.

    Parameters
    ----------
    failing_test_units
        The number of failing test units.
    threshold
        The maximum number of failing test units to allow.

    Returns
    -------
        `True` when test units pass below the threshold level for failing test units, `False`
        otherwise.
    """

    if threshold is None:
        return False

    return failing_test_units < threshold


@dataclass
class Actions:
    """
    Definition of action values.

    Actions complement threshold values by defining what action should be taken when a threshold
    level is reached. The action can be a string or a `Callable`. When a string is used, it is
    interpreted as a message to be displayed. When a `Callable` is used, it will be invoked at
    interrogation time if the threshold level is met or exceeded.

    There are three threshold levels: 'warning', 'error', and 'critical'. These levels correspond
    to different levels of severity when a threshold is reached. Those thresholds can be defined
    using the [`Thresholds`](`pointblank.Thresholds`) class or various shorthand forms. Actions
    don't have to be defined for all threshold levels; if an action is not defined for a level in
    exceedance, no action will be taken. Likewise, there is no negative consequence (other than a
    no-op) for defining actions for thresholds that don't exist (e.g., setting an action for the
    'critical' level when no corresponding 'critical' threshold has been set).

    Parameters
    ----------
    warning
        A string, `Callable`, or list of `Callable`/string values for the 'warning' level. Using
        `None` means no action should be performed at the 'warning' level.
    error
        A string, `Callable`, or list of `Callable`/string values for the 'error' level. Using
        `None` means no action should be performed at the 'error' level.
    critical
        A string, `Callable`, or list of `Callable`/string values for the 'critical' level. Using
        `None` means no action should be performed at the 'critical' level.
    default
        A string, `Callable`, or list of `Callable`/string values for all threshold levels. This
        parameter can be used to set the same action for all threshold levels. If an action is
        defined for a specific threshold level, it will override the action set for all levels.
    highest_only
        A boolean value that, when set to `True` (the default), results in executing only the action
        for the highest threshold level that is exceeded. Useful when you want to ensure that only
        the most severe action is taken when multiple threshold levels are exceeded.

    Returns
    -------
    Actions
        An `Actions` object. This can be used when using the [`Validate`](`pointblank.Validate`)
        class (to set actions for meeting different threshold levels globally) or when defining
        validation steps like [`col_vals_gt()`](`pointblank.Validate.col_vals_gt`) (so that actions
        are scoped to individual validation steps, overriding any globally set actions).

    Types of Actions
    ----------------
    Actions can be defined in different ways:

    1. **String**: A message to be displayed when the threshold level is met or exceeded.
    2. **Callable**: A function that is called when the threshold level is met or exceeded.
    3. **List of Strings/Callables**: Multiple messages or functions to be called when the threshold
       level is met or exceeded.

    The actions are executed at interrogation time when the threshold level assigned to the action
    is exceeded by the number or proportion of failing test units. When providing a string, it will
    simply be printed to the console. A callable will also be executed at the time of interrogation.
    If providing a list of strings or callables, each item in the list will be executed in order.
    Such a list can contain a mix of strings and callables.

    String Templating
    -----------------
    When using a string as an action, you can include placeholders for the following variables:

    - `{type}`: The validation step type where the action is executed (e.g., 'col_vals_gt',
    'col_vals_lt', etc.)
    - `{level}`: The threshold level where the action is executed ('warning', 'error', or
    'critical')
    - `{step}` or `{i}`: The step number in the validation workflow where the action is executed
    - `{col}` or `{column}`: The column name where the action is executed (for a step without a
    column, 'all columns' for `rows_distinct()` and `rows_complete()` or 'the table' otherwise, in
    the language of the validation's `lang=`)
    - `{val}` or `{value}`: An associated value for the validation method (e.g., the value to
    compare against in a 'col_vals_gt' validation step, or the count in a 'row_count_match' step);
    it's empty for a step without one
    - `{n_failed}`: The number of failing test units in the step
    - `{n}`: The number of test units in the step (for most steps, the number of rows)
    - `{time}`: A datetime value for when the action was executed

    The first two placeholders can also be used in uppercase (e.g., `{TYPE}` or `{LEVEL}`) and the
    corresponding values will be displayed in uppercase. The placeholders are replaced with the
    actual values during interrogation.

    For example, the string `"{LEVEL}: '{type}' threshold exceeded for column {col}."` will be
    displayed as `"WARNING: 'col_vals_gt' threshold exceeded for column a."` when the 'warning'
    threshold is exceeded in a 'col_vals_gt' validation step involving column `a`.

    Crafting Callables with `get_action_metadata()`
    -----------------------------------------------
    When creating a callable function to be used as an action, you can use the
    [`get_action_metadata()`](`pointblank.get_action_metadata`) function to retrieve metadata about
    the step where the action is executed. This metadata contains information about the validation
    step, including the step type, level, step number, column name, and associated value. You can
    use this information to craft your action message or to take specific actions based on the
    metadata provided.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False)
    ```

    Let's define both threshold values and actions for a data validation workflow. We'll set these
    thresholds and actions globally for all validation steps. In this specific example, the only
    actions we'll define are for the 'critical' level:

    ```{python}
    import pointblank as pb

    validation = (
        pb.Validate(
            data=pb.load_dataset(dataset="game_revenue", tbl_type="duckdb"),
            thresholds=pb.Thresholds(warning=0.05, error=0.10, critical=0.15),
            actions=pb.Actions(critical="Major data quality issue found in step {step}."),
        )
        .col_vals_regex(columns="player_id", pattern=r"[A-Z]{12}[0-9]{3}")
        .col_vals_gt(columns="item_revenue", value=0.05)
        .col_vals_gt(columns="session_duration", value=15)
        .interrogate()
    )

    validation
    ```

    Because we set the 'critical' action to display `"Major data quality issue found."` in the
    console, this message will be displayed if the number of failing test units exceeds the
    'critical' threshold (set to 15% of the total number of test units). In step 3 of the validation
    workflow, the 'critical' threshold is exceeded, so the message is displayed in the console.

    Actions can be defined locally for individual validation steps, which will override any global
    actions set at the beginning of the validation workflow. Here's a variation of the above example
    where we set global threshold values but assign an action only for an individual validation
    step:

    ```{python}
    def dq_issue():
        from datetime import datetime

        print(f"Data quality issue found ({datetime.now()}).")

    validation = (
        pb.Validate(
            data=pb.load_dataset(dataset="game_revenue", tbl_type="duckdb"),
            thresholds=pb.Thresholds(warning=0.05, error=0.10, critical=0.15),
        )
        .col_vals_regex(columns="player_id", pattern=r"[A-Z]{12}[0-9]{3}")
        .col_vals_gt(columns="item_revenue", value=0.05)
        .col_vals_gt(
            columns="session_duration",
            value=15,
            actions=pb.Actions(warning=dq_issue),
        )
        .interrogate()
    )

    validation
    ```

    In this case, the 'warning' action is set to call the `dq_issue()` function. This action is
    only executed when the 'warning' threshold is exceeded in the 'session_duration' column. Because
    all three thresholds are exceeded in step 3, the 'warning' action of executing the function
    occurs (resulting in a message being printed to the console). If actions were set for the other
    two threshold levels, they would also be executed.

    See Also
    --------
    get_action_metadata : Get metadata about the step where an action is executed.
    FinalActions : Define actions that run after all validation steps are done.
    """

    warning: str | Callable | list[str | Callable] | None = None
    error: str | Callable | list[str | Callable] | None = None
    critical: str | Callable | list[str | Callable] | None = None
    default: str | Callable | list[str | Callable] | None = None
    highest_only: bool = True

    def __post_init__(self) -> None:
        self.warning = self._ensure_list(self.warning)
        self.error = self._ensure_list(self.error)
        self.critical = self._ensure_list(self.critical)

        if self.default is not None:
            self.default = self._ensure_list(self.default)

        # For any unset threshold level, set the default action
        if self.warning is None:
            self.warning = self.default
        if self.error is None:
            self.error = self.default
        if self.critical is None:
            self.critical = self.default

    def _ensure_list(
        self, value: str | Callable | list[str | Callable] | None
    ) -> list[str | Callable] | None:
        if value is None:
            return None
        items = value if isinstance(value, list) else [value]
        # Only strings and callables are run (anything else would be skipped without a word)
        if not all(isinstance(item, str) or callable(item) for item in items):
            raise TypeError(
                "Actions must be strings, callables, or lists of strings/callables. Got "
                f"{value!r} instead."
            )
        return cast(list[str | Callable], items)

    def __repr__(self) -> str:
        return f"Actions(warning={self.warning}, error={self.error}, critical={self.critical})"

    def __str__(self) -> str:
        return self.__repr__()

    def _get_action(self, level: str) -> list[str | Callable]:
        return getattr(self, level)


@dataclass
class FinalActions:
    """
    Define actions to be taken after validation is complete.

    Final actions are executed after all validation steps have been completed. They provide a
    mechanism to respond to the overall validation results, such as sending alerts when critical
    failures are detected or generating summary reports.

    Parameters
    ----------
    *actions
        One or more actions to execute after validation. An action can be (1) a callable function
        that will be executed with no arguments, or (2) a string message that will be printed to the
        console.

    Returns
    -------
    FinalActions
        An `FinalActions` object. This can be used when using the
        [`Validate`](`pointblank.Validate`) class (to set final actions for the validation
        workflow).

    Types of Actions
    ----------------
    Final actions can be defined in two different ways:

    1. **String**: A message to be displayed when the validation is complete.
    2. **Callable**: A function that is called when the validation is complete.

    The actions are executed at the end of the validation workflow. When providing a string, it will
    simply be printed to the console. A callable will also be executed at the time of validation
    completion. Several strings and callables can be provided to the `FinalActions` class, and
    they will be executed in the order they are provided.

    Crafting Callables with `get_validation_summary()`
    -------------------------------------------------
    When creating a callable function to be used as a final action, you can use the
    [`get_validation_summary()`](`pointblank.get_validation_summary`) function to retrieve the
    summary of the validation results. This summary contains information about the validation
    workflow, including the number of test units, the number of failing test units, and the
    threshold levels that were exceeded. You can use this information to craft your final action
    message or to take specific actions based on the validation results.

    Examples
    --------
    Final actions provide a powerful way to respond to the overall results of a validation workflow.
    They're especially useful for sending notifications, generating reports, or taking corrective
    actions based on the complete validation outcome.

    The following example shows how to create a final action that checks for critical failures
    and sends an alert. The `d` column of the `small_table` dataset has many values that aren't
    greater than `1000`, so the step reaches the 'critical' threshold:

    ```{python}
    import pointblank as pb

    def send_alert():
        summary = pb.get_validation_summary()
        if summary["highest_severity"] == "critical":
            print(f"ALERT: Critical validation failures found in {summary['tbl_name']}")

    validation = (
        pb.Validate(
            data=pb.load_dataset("small_table"),
            tbl_name="small_table",
            thresholds=(1, 2, 3),
            final_actions=pb.FinalActions(send_alert),
        )
        .col_vals_gt(columns="d", value=1000)
        .interrogate()
    )
    ```

    In this example, the `send_alert()` function is defined to check the validation summary for
    critical failures. Since some were found, the alert message was printed. The function is
    passed to the `FinalActions` class, which ensures it will be executed after all validation steps
    are complete. Note that we used the
    [`get_validation_summary()`](`pointblank.get_validation_summary`) function to retrieve the
    summary of the validation results to help craft the alert message.

    Multiple final actions can be provided in a sequence. They will be executed in the order they
    are specified after all validation steps have completed. Here, a string message is followed by
    the `send_alert()` function and a second function that prints a count of the failing steps:

    ```{python}
    def log_counts():
        summary = pb.get_validation_summary()
        print(f"{summary['n_failing_steps']} of {summary['n_steps']} steps had failures")

    validation = (
        pb.Validate(
            data=pb.load_dataset("small_table"),
            tbl_name="small_table",
            thresholds=(1, 2, 3),
            final_actions=pb.FinalActions(
                "Validation complete.",  # a string message
                send_alert,              # a callable function
                log_counts,              # another callable function
            ),
        )
        .col_vals_gt(columns="d", value=1000)
        .col_vals_not_null(columns="c")
        .col_exists(columns="a")
        .interrogate()
    )
    ```

    The three outputs appear in the order the actions were given. A string action is printed as
    is, while the functions can use the summary to decide what to do. Two of the three steps have
    failures (`d` has values of `1000` or less and `c` has missing values), and only the
    `~~pointblank.Validate.col_exists()` step passes.

    See Also
    --------
    get_validation_summary : Get a summary of the validation results inside a final action.
    Actions : Define actions that run when a step exceeds a threshold.
    """

    actions: list | str | Callable

    def __init__(self, *actions) -> None:
        # Check that all arguments are either strings or callables
        for arg in actions:
            if not isinstance(arg, (str, Callable)) and not (
                isinstance(arg, list) and all(isinstance(item, (str, Callable)) for item in arg)
            ):
                raise TypeError(
                    f"All final actions must be strings, callables, or lists of strings/callables. "
                    f"Got {type(arg).__name__} instead."
                )

        if len(actions) == 0:
            self.actions = []
        elif len(actions) == 1:
            # If a single action is provided, store it directly (not in a list)
            self.actions = actions[0]
        else:
            # Multiple actions, store as a flat list (any of them can be a list of actions)
            self.actions = [
                item for arg in actions for item in (arg if isinstance(arg, list) else [arg])
            ]

    def __repr__(self) -> str:
        if isinstance(self.actions, list):
            action_reprs = ", ".join(
                f"'{a}'" if isinstance(a, str) else getattr(a, "__name__", repr(a))
                for a in self.actions
            )
            return f"FinalActions([{action_reprs}])"
        elif isinstance(self.actions, str):
            return f"FinalActions('{self.actions}')"
        elif callable(self.actions):
            return f"FinalActions({getattr(self.actions, '__name__', repr(self.actions))})"
        else:
            return f"FinalActions({self.actions})"  # pragma: no cover

    def __str__(self) -> str:
        return self.__repr__()
