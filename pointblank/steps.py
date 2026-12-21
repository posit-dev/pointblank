from __future__ import annotations

import datetime
import inspect
from typing import TYPE_CHECKING, Any, Callable, Literal

from pointblank.contract import Step

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from pathlib import Path

    from pointblank._baseline import Anomaly, Baseline
    from pointblank._nested import ListColumn
    from pointblank._typing import SegmentSpec, Tolerance
    from pointblank.column import Column, ColumnSelector, ColumnSelectorNarwhals
    from pointblank.geo import GeoPoint
    from pointblank.missing import MissingSpec
    from pointblank.schema import Schema
    from pointblank.thresholds import Actions, Thresholds

__all__ = ["Steps"]


class Steps:
    """A reusable collection of validation step definitions.

    A `Steps` object is a list of validation steps that isn't attached to any table. You build it
    with the same methods you'd call on a [`Validate`](`pointblank.Validate`) object
    (`~~pointblank.Steps.col_vals_not_null()`, `~~pointblank.Steps.rows_distinct()`,
    `~~pointblank.Steps.col_vals_regex()`, and so on), but each call only records the step. Nothing
    is checked until the collection is added to a validation with
    [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and that validation is interrogated.

    This makes it possible to write a group of checks once and use it in many places. Many tables
    share the same rules: every table with a customer ID needs that ID to be present and unique,
    and every table with an email column needs valid addresses. Without `Steps`, those rules get
    copied into each validation and drift apart over time. With `Steps`, you define them in one
    place (a shared module, for example), name them for what they check (`id_checks`,
    `contact_checks`), and add them to whichever validations need them. Each validation keeps its
    own table, thresholds, actions, and metadata, and can mix shared steps with its own.

    Since the methods have the same signatures as the `Validate` methods they mirror, you get the
    same argument names, defaults, and editor completion, and a misspelled argument raises a
    `TypeError` as soon as the step is recorded.

    Parameters
    ----------
    steps
        An optional list of [`Step`](`pointblank.Step`) objects to start the collection with.
        This is useful when step definitions come from data (a configuration file, for example)
        rather than from method calls.

    Returns
    -------
    Steps
        A `Steps` object. Add steps to it with its validation methods, and apply it with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`).

    Recording Steps
    ---------------
    Each validation method records one step and returns the same `Steps` object, so calls can be
    chained. All of the row-based and table-level validation methods are available, from
    `~~pointblank.Steps.col_vals_gt()` to `~~pointblank.Steps.tbl_reconcile()`, including
    `~~pointblank.Steps.col_vals_scored()`. The aggregation methods (`col_sum_*()`, `col_avg_*()`,
    and `col_sd_*()`), `specially()`, and `prompt()` aren't, so add those directly to the
    validation.

    Because each method adds to the object it's called on, a collection isn't copied when you add
    to it. Calling a method on a shared collection (e.g., `extended = id_checks.col_exists(...)`)
    adds the step to `id_checks` itself, and `extended` is the same object. To build variations,
    keep the shared parts in separate collections and add several of them to a validation.

    Printing a `Steps` object lists its steps with the arguments that differ from the defaults,
    and `len()` gives the number of steps.

    Applying Steps to a Validation
    ------------------------------
    [`Validate.add_steps()`](`pointblank.Validate.add_steps`) appends the recorded steps to a
    validation, in order, as if each method had been called on it directly. It takes any number of
    `Steps` objects (and also `Validate` objects, whose steps it copies), and has options for
    adapting the steps to the validation at hand:

    - `columns_map=` renames columns in the steps, so that the same collection works on tables that
    name a column differently (e.g., `{"customer_id": "cust_id"}`)
    - `thresholds=` and `active=` replace the thresholds and active state of every added step
    - `exclude=` skips steps by method name or by their 1-based position in a collection

    Steps, Step, and Contract
    -------------------------
    A [`Step`](`pointblank.Step`) is a single step stored as data: a method name and a dictionary
    of arguments. A `Steps` object holds a list of them, built with method calls instead. A
    [`Contract`](`pointblank.Contract`) also holds a list of `Step` objects, together with a schema
    and metadata (an owner, a version, consumers), and can be saved as YAML. Use `Steps` for
    reusable building blocks inside Python code, and a `Contract` for an agreement about a table
    that's shared, versioned, and enforced at a pipeline boundary. The two work together: a
    contract compiled with [`to_validate()`](`pointblank.Contract.to_validate`) is an ordinary
    validation, so collections can be added to it with `add_steps()`.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's build two collections of checks for customer data. The first covers identifiers (each
    customer ID must be present and appear only once), and the second covers contact details
    (email addresses must look valid, and the country must be one of three codes).

    ```{python}
    import pointblank as pb
    import polars as pl

    id_checks = (
        pb.Steps()
        .col_vals_not_null(columns="customer_id")
        .rows_distinct(columns_subset="customer_id")
    )

    contact_checks = (
        pb.Steps()
        .col_vals_regex(columns="email", pattern=r"^[^@]+@[^@]+\\.[a-z]+$")
        .col_vals_in_set(columns="country", set=["CA", "MX", "US"])
    )

    id_checks
    ```

    Displaying a collection lists its steps and their arguments. No table is involved yet.

    Now let's apply both collections to a table of customers from a CRM system. The validation is
    created as usual, and `add_steps()` appends the four recorded steps before interrogation.

    ```{python}
    crm_customers = pl.DataFrame(
        {
            "customer_id": [1, 2, 3, 3, 5],
            "email": ["a@x.com", "b@y.org", "c-at-z.com", "d@w.net", "e@v.io"],
            "country": ["US", "CA", "US", "MX", "BR"],
        }
    )

    (
        pb.Validate(data=crm_customers, tbl_name="crm_customers")
        .add_steps(id_checks, contact_checks)
        .interrogate()
    )
    ```

    The report has one step per recorded step, in the order they were added. Customer ID `3`
    appears twice, so both of its rows fail the `~~pointblank.Steps.rows_distinct` step. The address
    `"c-at-z.com"` fails the email pattern, and the country `"BR"` isn't in the allowed set.

    The same collections can check a table from a billing system, where the ID column is called
    `cust_id`. The `columns_map=` argument renames the column in the added steps, and
    `thresholds=` gives every added step a warning threshold of one failing test unit.

    ```{python}
    billing_accounts = pl.DataFrame(
        {
            "cust_id": [10, 11, None, 13],
            "email": ["f@x.com", "g@y.com", "h@z.com", "i@w"],
            "country": ["US", "US", "CA", "US"],
        }
    )

    (
        pb.Validate(data=billing_accounts, tbl_name="billing_accounts")
        .add_steps(
            id_checks,
            contact_checks,
            columns_map={"customer_id": "cust_id"},
            thresholds=pb.Thresholds(warning=1),
        )
        .interrogate()
    )
    ```

    The ID steps now check `cust_id`, and one account is missing its ID. The address `"i@w"`
    has no domain suffix, so it fails the email pattern. Both failing steps reach the warning
    threshold.

    See Also
    --------
    Validate.add_steps : Add the steps in one or more collections to a validation.
    Step : A single validation step stored as data.
    Contract : A schema, steps, and metadata that make up an agreement about a table.
    """

    def __init__(self, steps: list[Step] | None = None) -> None:
        if steps is not None and (
            not isinstance(steps, (list, tuple)) or not all(isinstance(s, Step) for s in steps)
        ):
            raise TypeError(
                "`steps=` must be a list of `Step` objects (e.g., "
                '[pb.Step("col_vals_not_null", columns="id")]).'
            )
        self._steps: list[Step] = list(steps) if steps is not None else []

    def _add(self, method: str, /, **kwargs: Any) -> Steps:
        self._steps.append(Step(method, **kwargs))
        return self

    def __len__(self) -> int:
        return len(self._steps)

    @staticmethod
    def _is_default(key: str, value: Any, method: str | None = None) -> bool:
        # The default is that of the `Validate` method (a step can also be of a method that
        # `Steps` doesn't have, given as a `Step`)
        from pointblank.validate import Validate

        validate_method = getattr(Validate, method, None) if method is not None else None
        parameter = (
            inspect.signature(validate_method).parameters.get(key)
            if callable(validate_method)
            else None
        )
        if parameter is None or parameter.default is inspect.Parameter.empty:
            return value is None
        if value is parameter.default:
            return True
        try:
            return bool(value == parameter.default)
        except Exception:
            # (e.g., a table, whose `==` isn't one value)
            return False

    def __repr__(self) -> str:
        lines = []
        for i, step in enumerate(self._steps):
            shown = {
                k: v for k, v in step.kwargs.items() if not self._is_default(k, v, step.method)
            }
            if shown:
                kwargs_str = ", ".join(f"{k}={v!r}" for k, v in shown.items())
                lines.append(f"  {i + 1}. {step.method}({kwargs_str})")
            else:
                lines.append(f"  {i + 1}. {step.method}()")
        header = f"Steps({len(self._steps)} step{'s' if len(self._steps) != 1 else ''})"
        if not lines:
            return header
        return header + "\n" + "\n".join(lines)

    def _repr_html_(self) -> str:
        from pointblank._utils_html import _create_steps_html

        return _create_steps_html(self)

    # -- Validation methods -------------------------------------------------------
    # Each method mirrors the corresponding Validate method signature but simply
    # records the call as a Step for later application via add_steps().

    def col_vals_gt(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_gt()` step to the collection.

        The step records a call to [`Validate.col_vals_gt()`](`pointblank.Validate.col_vals_gt`),
        which checks whether column values are greater than a fixed value or the values in another
        column. It takes the same arguments as that method, so see its reference page for what each
        one does. Nothing is checked when the step is recorded: it runs when the collection is added
        to a validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the
        validation is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_gt",
            columns=columns,
            value=value,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_lt(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_lt()` step to the collection.

        The step records a call to [`Validate.col_vals_lt()`](`pointblank.Validate.col_vals_lt`),
        which checks whether column values are less than a fixed value or the values in another
        column. It takes the same arguments as that method, so see its reference page for what each
        one does. Nothing is checked when the step is recorded: it runs when the collection is added
        to a validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the
        validation is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_lt",
            columns=columns,
            value=value,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_eq(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_eq()` step to the collection.

        The step records a call to [`Validate.col_vals_eq()`](`pointblank.Validate.col_vals_eq`),
        which checks whether column values are equal to a fixed value or the values in another
        column. It takes the same arguments as that method, so see its reference page for what each
        one does. Nothing is checked when the step is recorded: it runs when the collection is added
        to a validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the
        validation is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_eq",
            columns=columns,
            value=value,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_ne(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_ne()` step to the collection.

        The step records a call to [`Validate.col_vals_ne()`](`pointblank.Validate.col_vals_ne`),
        which checks whether column values are not equal to a fixed value or the values in another
        column. It takes the same arguments as that method, so see its reference page for what each
        one does. Nothing is checked when the step is recorded: it runs when the collection is added
        to a validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the
        validation is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_ne",
            columns=columns,
            value=value,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_ge(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_ge()` step to the collection.

        The step records a call to [`Validate.col_vals_ge()`](`pointblank.Validate.col_vals_ge`),
        which checks whether column values are greater than or equal to a fixed value or the values
        in another column. It takes the same arguments as that method, so see its reference page for
        what each one does. Nothing is checked when the step is recorded: it runs when the
        collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_ge",
            columns=columns,
            value=value,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_le(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_le()` step to the collection.

        The step records a call to [`Validate.col_vals_le()`](`pointblank.Validate.col_vals_le`),
        which checks whether column values are less than or equal to a fixed value or the values in
        another column. It takes the same arguments as that method, so see its reference page for
        what each one does. Nothing is checked when the step is recorded: it runs when the
        collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_le",
            columns=columns,
            value=value,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_between(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        left: float | int | Column,
        right: float | int | Column,
        inclusive: tuple[bool, bool] = (True, True),
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_between()` step to the collection.

        The step records a call to
        [`Validate.col_vals_between()`](`pointblank.Validate.col_vals_between`), which checks
        whether column values lie between two bounds, given as fixed values or other columns. It
        takes the same arguments as that method, so see its reference page for what each one does.
        Nothing is checked when the step is recorded: it runs when the collection is added to a
        validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation
        is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_between",
            columns=columns,
            left=left,
            right=right,
            inclusive=inclusive,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_outside(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        left: float | int | Column,
        right: float | int | Column,
        inclusive: tuple[bool, bool] = (True, True),
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_outside()` step to the collection.

        The step records a call to
        [`Validate.col_vals_outside()`](`pointblank.Validate.col_vals_outside`), which checks
        whether column values lie outside two bounds, given as fixed values or other columns. It
        takes the same arguments as that method, so see its reference page for what each one does.
        Nothing is checked when the step is recorded: it runs when the collection is added to a
        validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation
        is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_outside",
            columns=columns,
            left=left,
            right=right,
            inclusive=inclusive,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_in_set(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        set: Collection[Any],
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_in_set()` step to the collection.

        The step records a call to
        [`Validate.col_vals_in_set()`](`pointblank.Validate.col_vals_in_set`), which checks whether
        column values belong to a set of allowed values. It takes the same arguments as that method,
        so see its reference page for what each one does. Nothing is checked when the step is
        recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_in_set",
            columns=columns,
            set=set,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_not_in_set(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        set: Collection[Any],
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_not_in_set()` step to the collection.

        The step records a call to
        [`Validate.col_vals_not_in_set()`](`pointblank.Validate.col_vals_not_in_set`), which checks
        whether column values avoid a set of disallowed values. It takes the same arguments as that
        method, so see its reference page for what each one does. Nothing is checked when the step
        is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_not_in_set",
            columns=columns,
            set=set,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_increasing(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        allow_stationary: bool = False,
        decreasing_tol: float | None = None,
        na_pass: bool = False,
        order_by: str | list[str] | None = None,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_increasing()` step to the collection.

        The step records a call to
        [`Validate.col_vals_increasing()`](`pointblank.Validate.col_vals_increasing`), which checks
        whether column values increase from row to row. It takes the same arguments as that method,
        so see its reference page for what each one does. Nothing is checked when the step is
        recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_increasing",
            columns=columns,
            allow_stationary=allow_stationary,
            decreasing_tol=decreasing_tol,
            na_pass=na_pass,
            order_by=order_by,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_decreasing(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        allow_stationary: bool = False,
        increasing_tol: float | None = None,
        na_pass: bool = False,
        order_by: str | list[str] | None = None,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_decreasing()` step to the collection.

        The step records a call to
        [`Validate.col_vals_decreasing()`](`pointblank.Validate.col_vals_decreasing`), which checks
        whether column values decrease from row to row. It takes the same arguments as that method,
        so see its reference page for what each one does. Nothing is checked when the step is
        recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_decreasing",
            columns=columns,
            allow_stationary=allow_stationary,
            increasing_tol=increasing_tol,
            na_pass=na_pass,
            order_by=order_by,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_not_outlier(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        method: Literal["mad", "iqr", "zscore"] = "mad",
        k: float | None = None,
        window: int | None = None,
        order_by: str | list[str] | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_not_outlier()` step to the collection.

        The step records a call to
        [`Validate.col_vals_not_outlier()`](`pointblank.Validate.col_vals_not_outlier`), which
        checks that the values of a numeric column aren't outliers (far from the rest of the
        column, or from the values just before them). It takes the same arguments as that method,
        so see its reference page for what each one does. Nothing is checked when the step is
        recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_not_outlier",
            columns=columns,
            method=method,
            k=k,
            window=window,
            order_by=order_by,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_within_runs(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        runs: list[Any],
        keys: str | list[str],
        method: Literal["zscore", "mad", "iqr", "range"] = "zscore",
        k: float | None = None,
        spread: Literal["pooled", "key"] | None = None,
        atol: float = 0,
        rtol: float = 0,
        min_runs: int = 2,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_within_runs()` step to the collection.

        The step records a call to
        [`Validate.col_vals_within_runs()`](`pointblank.Validate.col_vals_within_runs`), which
        checks each value of a numeric column against the spread of several reference runs at
        the same key. It takes the same arguments as that method, so see its reference page for
        what each one does. Nothing is checked when the step is recorded: it runs when the
        collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_within_runs",
            columns=columns,
            runs=runs,
            keys=keys,
            method=method,
            k=k,
            spread=spread,
            atol=atol,
            rtol=rtol,
            min_runs=min_runs,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_null(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_null()` step to the collection.

        The step records a call to
        [`Validate.col_vals_null()`](`pointblank.Validate.col_vals_null`), which checks whether
        column values are all Null. It takes the same arguments as that method, so see its reference
        page for what each one does. Nothing is checked when the step is recorded: it runs when the
        collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_null",
            columns=columns,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_not_null(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_not_null()` step to the collection.

        The step records a call to
        [`Validate.col_vals_not_null()`](`pointblank.Validate.col_vals_not_null`), which checks
        whether column values are free of Nulls. It takes the same arguments as that method, so see
        its reference page for what each one does. Nothing is checked when the step is recorded: it
        runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_not_null",
            columns=columns,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_blank(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_blank()` step to the collection.

        The step records a call to
        [`Validate.col_vals_blank()`](`pointblank.Validate.col_vals_blank`), which checks
        whether column values are blank strings (empty or whitespace only). It takes the same arguments as that method, so see its
        reference page for what each one does. Nothing is checked when the step is recorded: it
        runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_blank",
            columns=columns,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_not_blank(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_not_blank()` step to the collection.

        The step records a call to
        [`Validate.col_vals_not_blank()`](`pointblank.Validate.col_vals_not_blank`), which checks
        whether column values are not blank strings (empty or whitespace only). It takes the same arguments as that method, so see its
        reference page for what each one does. Nothing is checked when the step is recorded: it
        runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_not_blank",
            columns=columns,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_regex(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        pattern: str,
        na_pass: bool = False,
        inverse: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_regex()` step to the collection.

        The step records a call to
        [`Validate.col_vals_regex()`](`pointblank.Validate.col_vals_regex`), which checks whether
        column values match a regular expression. It takes the same arguments as that method, so see
        its reference page for what each one does. Nothing is checked when the step is recorded: it
        runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_regex",
            columns=columns,
            pattern=pattern,
            na_pass=na_pass,
            inverse=inverse,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_within_spec(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        spec: str,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_within_spec()` step to the collection.

        The step records a call to
        [`Validate.col_vals_within_spec()`](`pointblank.Validate.col_vals_within_spec`), which
        checks whether column values fit a specification such as an email address, URL, or postal
        code. It takes the same arguments as that method, so see its reference page for what each
        one does. Nothing is checked when the step is recorded: it runs when the collection is added
        to a validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the
        validation is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_within_spec",
            columns=columns,
            spec=spec,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_str_len(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        min_val: int | None = None,
        max_val: int | None = None,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_str_len()` step to the collection.

        The step records a call to
        [`Validate.col_vals_str_len()`](`pointblank.Validate.col_vals_str_len`), which checks
        whether the lengths of string values fall within given bounds. It takes the same arguments
        as that method, so see its reference page for what each one does. Nothing is checked when
        the step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_str_len",
            columns=columns,
            min_val=min_val,
            max_val=max_val,
            na_pass=na_pass,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_scored(
        self,
        columns: str | list[str],
        scorer: Callable[..., Any],
        min_val: float | None = None,
        max_val: float | None = None,
        na_pass: bool = False,
        cache: bool | str | Path = True,
        keep_scores: bool = True,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_scored()` step to the collection.

        The step records a call to
        [`Validate.col_vals_scored()`](`pointblank.Validate.col_vals_scored`), which checks whether
        each row's score from a model falls within given bounds. It takes the same arguments as
        that method, so see its reference page for what each one does. Nothing is checked when the
        step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_scored",
            columns=columns,
            scorer=scorer,
            min_val=min_val,
            max_val=max_val,
            na_pass=na_pass,
            cache=cache,
            keep_scores=keep_scores,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_chat_format(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        roles: Sequence[str] = ("system", "user", "assistant"),
        alternate: bool = True,
        first_role: str | None = None,
        last_role: str | None = None,
        allow_empty: bool = False,
        role_key: str = "role",
        content_key: str = "content",
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_chat_format()` step to the collection.

        The step records a call to
        [`Validate.col_vals_chat_format()`](`pointblank.Validate.col_vals_chat_format`), which checks whether each value is a
        well-formed conversation (a list of messages with roles). It takes the same arguments as
        that method, so see its reference page for what each one does. Nothing is checked when the
        step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_chat_format",
            columns=columns,
            roles=roles,
            alternate=alternate,
            first_role=first_role,
            last_role=last_role,
            allow_empty=allow_empty,
            role_key=role_key,
            content_key=content_key,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_valid(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        allow_empty: bool = False,
        allow_null_island: bool = False,
        allow_antimeridian_jump: bool = False,
        orientation: Literal["ccw", "cw"] | None = None,
        crs_area: bool = False,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_valid()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_valid()`](`pointblank.Validate.col_vals_geo_valid`), which checks whether each geometry (or
        point) is valid. It takes the same arguments as that method, so see its reference page for
        what each one does. Nothing is checked when the step is recorded: it runs when the
        collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_valid",
            columns=columns,
            allow_empty=allow_empty,
            allow_null_island=allow_null_island,
            allow_antimeridian_jump=allow_antimeridian_jump,
            orientation=orientation,
            crs_area=crs_area,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_in_region(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        region: Any,
        boundary: bool = True,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_in_region()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_in_region()`](`pointblank.Validate.col_vals_geo_in_region`), which checks whether each geometry
        (or point) is inside a region. It takes the same arguments as that method, so see its
        reference page for what each one does. Nothing is checked when the step is recorded: it
        runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_in_region",
            columns=columns,
            region=region,
            boundary=boundary,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_type(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        types: str | list[str],
        dims: Literal["xy", "xyz", "xym", "xyzm"] | None = None,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_type()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_type()`](`pointblank.Validate.col_vals_geo_type`), which checks whether each geometry is of
        the given types. It takes the same arguments as that method, so see its reference page
        for what each one does. Nothing is checked when the step is recorded: it runs when the
        collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_type",
            columns=columns,
            types=types,
            dims=dims,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_precision(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        min_decimals: int,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_precision()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_precision()`](`pointblank.Validate.col_vals_geo_precision`), which checks whether each location has a coordinate with
        at least `min_decimals` decimals. It takes the same arguments as that method, so see its reference page
        for what each one does. Nothing is checked when the step is recorded: it runs when the
        collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_precision",
            columns=columns,
            min_decimals=min_decimals,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_not_stacked(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        max_rows: int = 1,
        decimals: int | None = None,
        within: float | None = None,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_not_stacked()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_not_stacked()`](`pointblank.Validate.col_vals_geo_not_stacked`), which checks whether no location is shared by more than
        `max_rows` rows. It takes the same arguments as that method, so see its reference page
        for what each one does. Nothing is checked when the step is recorded: it runs when the
        collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_not_stacked",
            columns=columns,
            max_rows=max_rows,
            decimals=decimals,
            within=within,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_speed(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        max_speed: float,
        order_by: str,
        by: str | list[str] | None = None,
        units: Literal["km/h", "m/s", "mph", "kn"] = "km/h",
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_speed()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_speed()`](`pointblank.Validate.col_vals_geo_speed`), which checks
        whether the points of each track move no faster than `max_speed`. It takes the same
        arguments as that method, so see its reference page for what each one does. Nothing is
        checked when the step is recorded: it runs when the collection is added to a validation
        with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_speed",
            columns=columns,
            max_speed=max_speed,
            order_by=order_by,
            by=by,
            units=units,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_not_overlapping(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        max_overlap: float = 0,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_not_overlapping()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_not_overlapping()`](`pointblank.Validate.col_vals_geo_not_overlapping`),
        which checks whether the polygon of each row overlaps that of another row by more than
        `max_overlap`. It takes the same arguments as that method, so see its reference page for
        what each one does. Nothing is checked when the step is recorded: it runs when the
        collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_not_overlapping",
            columns=columns,
            max_overlap=max_overlap,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_coverage(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        gap_width: float = 0,
        match_vertices: bool = True,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_coverage()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_coverage()`](`pointblank.Validate.col_vals_geo_coverage`),
        which checks whether the polygons of a column form a valid coverage, with no gap narrower
        than `gap_width` (and, with `match_vertices=False`, whether or not their vertices match). It takes the same arguments as that method, so see its reference page
        for what each one does. Nothing is checked when the step is recorded: it runs when the
        collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_coverage",
            columns=columns,
            gap_width=gap_width,
            match_vertices=match_vertices,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_not_dangling(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        tolerance: float,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_not_dangling()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_not_dangling()`](`pointblank.Validate.col_vals_geo_not_dangling`),
        which checks whether any line of a column has a dangling end: an end within `tolerance`
        of a line that it doesn't touch. It takes the same arguments as that method, so see its
        reference page for what each one does. Nothing is checked when the step is recorded: it
        runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_not_dangling",
            columns=columns,
            tolerance=tolerance,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_noded(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        at: str = "vertices",
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_noded()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_noded()`](`pointblank.Validate.col_vals_geo_noded`),
        which checks whether the lines of a column meet each other only at their vertices (or,
        with `at="ends"`, only at their ends). It takes the same arguments as that method, so
        see its reference page for what each one does. Nothing is checked when the step is
        recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_noded",
            columns=columns,
            at=at,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_geo_not_isolated(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        max_distance: float,
        min_rows: int = 1,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_geo_not_isolated()` step to the collection.

        The step records a call to
        [`Validate.col_vals_geo_not_isolated()`](`pointblank.Validate.col_vals_geo_not_isolated`),
        which checks whether each point has at least `min_rows=` other rows within
        `max_distance=` of it. It takes the same arguments as that method, so see its reference
        page for what each one does. Nothing is checked when the step is recorded: it runs when
        the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_geo_not_isolated",
            columns=columns,
            max_distance=max_distance,
            min_rows=min_rows,
            format=format,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_geo_crs_match(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        crs: Any,
        exact: bool = False,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_geo_crs_match()` step to the collection.

        The step records a call to
        [`Validate.col_geo_crs_match()`](`pointblank.Validate.col_geo_crs_match`), which checks whether the CRS of a
        geometry column is the expected one. It takes the same arguments as that method, so see
        its reference page for what each one does. Nothing is checked when the step is recorded:
        it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_geo_crs_match",
            columns=columns,
            crs=crs,
            exact=exact,
            pre=pre,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_text_quality(
        self,
        columns: str | list[str],
        min_words: int | None = 50,
        max_words: int | None = 100_000,
        min_mean_word_length: float | None = 3,
        max_mean_word_length: float | None = 10,
        max_symbol_ratio: float | None = 0.1,
        max_bullet_lines: float | None = 0.9,
        max_ellipsis_lines: float | None = 0.3,
        min_alpha_words: float | None = 0.8,
        min_stop_words: int | None = 2,
        max_repeated_lines: float | None = 0.3,
        stop_words: Sequence[str] | None = None,
        na_pass: bool = True,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_text_quality()` step to the collection.

        The step records a call to
        [`Validate.col_vals_text_quality()`](`pointblank.Validate.col_vals_text_quality`), which
        checks text with the heuristic quality filters of web text (adding a validation step for
        each filter when the collection is added to a validation). It takes the same arguments as
        that method, so see its reference page for what each one does. Nothing is checked when
        the step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_text_quality",
            columns=columns,
            min_words=min_words,
            max_words=max_words,
            min_mean_word_length=min_mean_word_length,
            max_mean_word_length=max_mean_word_length,
            max_symbol_ratio=max_symbol_ratio,
            max_bullet_lines=max_bullet_lines,
            max_ellipsis_lines=max_ellipsis_lines,
            min_alpha_words=min_alpha_words,
            min_stop_words=min_stop_words,
            max_repeated_lines=max_repeated_lines,
            stop_words=stop_words,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_in_language(
        self,
        columns: str | list[str],
        expected: str | list[str] | None = None,
        expected_column: str | None = None,
        min_confidence: float = 0.5,
        backend: str | Callable[[str], Any] = "langid",
        model: str | None = None,
        na_pass: bool = False,
        cache: bool | str | Path = True,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_in_language()` step to the collection.

        The step records a call to
        [`Validate.col_vals_in_language()`](`pointblank.Validate.col_vals_in_language`), which
        checks whether text is in the expected language. It takes the same arguments as that
        method, so see its reference page for what each one does. Nothing is checked when the
        step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_in_language",
            columns=columns,
            expected=expected,
            expected_column=expected_column,
            min_confidence=min_confidence,
            backend=backend,
            model=model,
            na_pass=na_pass,
            cache=cache,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_token_len(
        self,
        columns: str | list[str],
        tokenizer: str | Any,
        min_val: int | None = None,
        max_val: int | None = None,
        na_pass: bool = False,
        cache: bool | str | Path = True,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_token_len()` step to the collection.

        The step records a call to
        [`Validate.col_vals_token_len()`](`pointblank.Validate.col_vals_token_len`), which checks
        whether the length of text in tokens is within bounds. It takes the same arguments as
        that method, so see its reference page for what each one does. Nothing is checked when
        the step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_token_len",
            columns=columns,
            tokenizer=tokenizer,
            min_val=min_val,
            max_val=max_val,
            na_pass=na_pass,
            cache=cache,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_no_pii(
        self,
        columns: str | list[str],
        entities: Sequence[str] | Mapping[str, str | None] = ("email", "phone", "credit_card"),
        na_pass: bool = True,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_no_pii()` step to the collection.

        The step records a call to
        [`Validate.col_vals_no_pii()`](`pointblank.Validate.col_vals_no_pii`), which checks
        whether text has no personal information (adding a validation step for each kind of
        information when the collection is added to a validation). It takes the same arguments
        as that method, so see its reference page for what each one does. Nothing is checked
        when the step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_no_pii",
            columns=columns,
            entities=entities,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_expr(
        self,
        expr: Any,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_expr()` step to the collection.

        The step records a call to
        [`Validate.col_vals_expr()`](`pointblank.Validate.col_vals_expr`), which checks column
        values with a custom expression. It takes the same arguments as that method, so see its
        reference page for what each one does. Nothing is checked when the step is recorded: it runs
        when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_expr",
            expr=expr,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_sql(
        self,
        condition: str,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_sql()` step to the collection.

        The step records a call to
        [`Validate.col_vals_sql()`](`pointblank.Validate.col_vals_sql`), which checks that each
        row meets a condition written in SQL. It takes the same arguments as that method, so see
        its reference page for what each one does. Nothing is checked when the step is recorded: it
        runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_sql",
            condition=condition,
            na_pass=na_pass,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_exists(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_exists()` step to the collection.

        The step records a call to [`Validate.col_exists()`](`pointblank.Validate.col_exists`),
        which checks whether one or more columns exist in the table. It takes the same arguments as
        that method, so see its reference page for what each one does. Nothing is checked when the
        step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_exists",
            columns=columns,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_pct_null(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        p: float | Baseline | Anomaly,
        tol: Tolerance = 0,
        thresholds: int | float | None | bool | tuple | dict | Thresholds = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_pct_null()` step to the collection.

        The step records a call to [`Validate.col_pct_null()`](`pointblank.Validate.col_pct_null`),
        which checks whether the percentage of Null values in a column matches an expected value. It
        takes the same arguments as that method, so see its reference page for what each one does.
        Nothing is checked when the step is recorded: it runs when the collection is added to a
        validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation
        is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_pct_null",
            columns=columns,
            p=p,
            tol=tol,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_pct_missing(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        missing: MissingSpec,
        max_pct: float,
        reason: str | None = None,
        category: str | None = None,
        thresholds: int | float | None | bool | tuple | dict | Thresholds = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_pct_missing()` step to the collection.

        The step records a call to
        [`Validate.col_pct_missing()`](`pointblank.Validate.col_pct_missing`), which checks whether
        the percentage of structured missing values in a column stays within a limit. It takes the
        same arguments as that method, so see its reference page for what each one does. Nothing is
        checked when the step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_pct_missing",
            columns=columns,
            missing=missing,
            max_pct=max_pct,
            reason=reason,
            category=category,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_missing_coded(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        missing: MissingSpec,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_missing_coded()` step to the collection.

        The step records a call to
        [`Validate.col_missing_coded()`](`pointblank.Validate.col_missing_coded`), which checks
        whether all missing values in a column are coded (no uncoded Nulls). It takes the same
        arguments as that method, so see its reference page for what each one does. Nothing is
        checked when the step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_missing_coded",
            columns=columns,
            missing=missing,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_missing_only_coded(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        missing: MissingSpec,
        allowed: Collection[Any] | None = None,
        min_val: float | int | None = None,
        max_val: float | int | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_missing_only_coded()` step to the collection.

        The step records a call to
        [`Validate.col_missing_only_coded()`](`pointblank.Validate.col_missing_only_coded`), which
        checks whether a column contains only documented missing-value codes and legitimate values.
        It takes the same arguments as that method, so see its reference page for what each one
        does. Nothing is checked when the step is recorded: it runs when the collection is added to
        a validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the
        validation is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_missing_only_coded",
            columns=columns,
            missing=missing,
            allowed=allowed,
            min_val=min_val,
            max_val=max_val,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def rows_distinct(
        self,
        columns_subset: str | list[str] | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `rows_distinct()` step to the collection.

        The step records a call to
        [`Validate.rows_distinct()`](`pointblank.Validate.rows_distinct`), which checks whether rows
        are distinct, across all columns or a subset of them. It takes the same arguments as that
        method, so see its reference page for what each one does. Nothing is checked when the step
        is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "rows_distinct",
            columns_subset=columns_subset,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def rows_near_distinct(
        self,
        columns: str | list[str],
        method: Literal["minhash", "exact"] = "minhash",
        threshold: float = 0.85,
        ngram: int = 5,
        num_perm: int = 128,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `rows_near_distinct()` step to the collection.

        The step records a call to
        [`Validate.rows_near_distinct()`](`pointblank.Validate.rows_near_distinct`), which checks that no row's text is a near
        duplicate of another's. It takes the same arguments as
        that method, so see its reference page for what each one does. Nothing is checked when the
        step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "rows_near_distinct",
            columns=columns,
            method=method,
            threshold=threshold,
            ngram=ngram,
            num_perm=num_perm,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def rows_not_contaminated(
        self,
        columns: str | list[str],
        reference: Any,
        reference_columns: str | list[str] | None = None,
        method: Literal["ngram", "exact", "minhash"] = "ngram",
        ngram: int | None = None,
        threshold: float = 0.8,
        num_perm: int = 128,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `rows_not_contaminated()` step to the collection.

        The step records a call to
        [`Validate.rows_not_contaminated()`](`pointblank.Validate.rows_not_contaminated`), which checks that no row's text overlaps
        with a reference set of texts (such as a benchmark). It takes the same arguments as
        that method, so see its reference page for what each one does. Nothing is checked when the
        step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "rows_not_contaminated",
            columns=columns,
            reference=reference,
            reference_columns=reference_columns,
            method=method,
            ngram=ngram,
            threshold=threshold,
            num_perm=num_perm,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def rows_complete(
        self,
        columns_subset: str | list[str] | None = None,
        blank_is_null: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `rows_complete()` step to the collection.

        The step records a call to
        [`Validate.rows_complete()`](`pointblank.Validate.rows_complete`), which checks whether rows
        are complete, with no missing values across all columns or a subset of them. It takes the
        same arguments as that method, so see its reference page for what each one does. Nothing is
        checked when the step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "rows_complete",
            columns_subset=columns_subset,
            blank_is_null=blank_is_null,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_missing_consistent(
        self,
        columns: list[str],
        missing: MissingSpec,
        when_reason: str,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_missing_consistent()` step to the collection.

        The step records a call to
        [`Validate.col_missing_consistent()`](`pointblank.Validate.col_missing_consistent`), which
        checks whether related columns share a consistent pattern of missingness for a given reason.
        It takes the same arguments as that method, so see its reference page for what each one
        does. Nothing is checked when the step is recorded: it runs when the collection is added to
        a validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the
        validation is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_missing_consistent",
            columns=columns,
            missing=missing,
            when_reason=when_reason,
            pre=pre,
            segments=segments,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_schema_match(
        self,
        schema: Schema,
        complete: bool = True,
        in_order: bool = True,
        case_sensitive_colnames: bool = True,
        case_sensitive_dtypes: bool = True,
        full_match_dtypes: bool = True,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_schema_match()` step to the collection.

        The step records a call to
        [`Validate.col_schema_match()`](`pointblank.Validate.col_schema_match`), which checks
        whether the table's columns and their types match a schema. It takes the same arguments as
        that method, so see its reference page for what each one does. Nothing is checked when the
        step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_schema_match",
            schema=schema,
            complete=complete,
            in_order=in_order,
            case_sensitive_colnames=case_sensitive_colnames,
            case_sensitive_dtypes=case_sensitive_dtypes,
            full_match_dtypes=full_match_dtypes,
            pre=pre,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def row_count_match(
        self,
        count: int | Baseline | Anomaly | Any,
        tol: Tolerance = 0,
        inverse: bool = False,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `row_count_match()` step to the collection.

        The step records a call to
        [`Validate.row_count_match()`](`pointblank.Validate.row_count_match`), which checks whether
        the table's row count matches an expected count or the count of another table. It takes the
        same arguments as that method, so see its reference page for what each one does. Nothing is
        checked when the step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "row_count_match",
            count=count,
            tol=tol,
            inverse=inverse,
            pre=pre,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def data_freshness(
        self,
        column: str,
        max_age: str | datetime.timedelta,
        reference_time: datetime.datetime | str | None = None,
        timezone: str | None = None,
        allow_tz_mismatch: bool = False,
        allow_future: bool | str | datetime.timedelta = False,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `data_freshness()` step to the collection.

        The step records a call to
        [`Validate.data_freshness()`](`pointblank.Validate.data_freshness`), which checks whether
        the latest value in a datetime column is recent enough. It takes the same arguments as that
        method, so see its reference page for what each one does. Nothing is checked when the step
        is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "data_freshness",
            column=column,
            max_age=max_age,
            reference_time=reference_time,
            timezone=timezone,
            allow_tz_mismatch=allow_tz_mismatch,
            allow_future=allow_future,
            pre=pre,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_count_match(
        self,
        count: int | Baseline | Anomaly | Any,
        inverse: bool = False,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_count_match()` step to the collection.

        The step records a call to
        [`Validate.col_count_match()`](`pointblank.Validate.col_count_match`), which checks whether
        the table's column count matches an expected count or the count of another table. It takes
        the same arguments as that method, so see its reference page for what each one does. Nothing
        is checked when the step is recorded: it runs when the collection is added to a validation
        with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_count_match",
            count=count,
            inverse=inverse,
            pre=pre,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def col_vals_in_table(
        self,
        columns: str | list[str],
        ref_table: Any,
        ref_column: str | list[str],
        na_pass: bool = False,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `col_vals_in_table()` step to the collection.

        The step records a call to
        [`Validate.col_vals_in_table()`](`pointblank.Validate.col_vals_in_table`), which checks
        whether column values exist in a column of a reference table (referential integrity). It
        takes the same arguments as that method, so see its reference page for what each one does.
        Nothing is checked when the step is recorded: it runs when the collection is added to a
        validation with [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation
        is interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "col_vals_in_table",
            columns=columns,
            ref_table=ref_table,
            ref_column=ref_column,
            na_pass=na_pass,
            pre=pre,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def tbl_match(
        self,
        tbl_compare: Any,
        keys: str | list[str] | None = None,
        columns: str | list[str] | None = None,
        column_map: dict[str, str] | None = None,
        tolerance: Any = None,
        normalize: dict[str, Any] | None = None,
        null_equal: bool = True,
        schema: str = "strict",
        dup_keys: str = "flag",
        order_by: str | list[str] | None = None,
        partitions: int | None = None,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `tbl_match()` step to the collection.

        The step records a call to [`Validate.tbl_match()`](`pointblank.Validate.tbl_match`), which
        checks whether the table matches a comparison table. It takes the same arguments as that
        method, so see its reference page for what each one does. Nothing is checked when the step
        is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "tbl_match",
            tbl_compare=tbl_compare,
            keys=keys,
            columns=columns,
            column_map=column_map,
            tolerance=tolerance,
            normalize=normalize,
            null_equal=null_equal,
            schema=schema,
            dup_keys=dup_keys,
            order_by=order_by,
            partitions=partitions,
            pre=pre,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def tbl_reconcile(
        self,
        tbl_compare: Any,
        keys: str | list[str] | None = None,
        measures: str | list[str] | None = None,
        agg: str | dict[str, Any] = "sum",
        tolerance: Any = None,
        column_map: dict[str, str] | None = None,
        partitions: int | None = None,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `tbl_reconcile()` step to the collection.

        The step records a call to
        [`Validate.tbl_reconcile()`](`pointblank.Validate.tbl_reconcile`), which checks whether
        aggregates of the table reconcile with those of a comparison table. It takes the same
        arguments as that method, so see its reference page for what each one does. Nothing is
        checked when the step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "tbl_reconcile",
            tbl_compare=tbl_compare,
            keys=keys,
            measures=measures,
            agg=agg,
            tolerance=tolerance,
            column_map=column_map,
            partitions=partitions,
            pre=pre,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )

    def conjointly(
        self,
        *exprs: Callable,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Steps:
        """Add a `conjointly()` step to the collection.

        The step records a call to [`Validate.conjointly()`](`pointblank.Validate.conjointly`),
        which checks whether several row-wise conditions all hold for each row. It takes the same
        arguments as that method, so see its reference page for what each one does. Nothing is
        checked when the step is recorded: it runs when the collection is added to a validation with
        [`Validate.add_steps()`](`pointblank.Validate.add_steps`) and the validation is
        interrogated.

        The expressions are recorded together in the step's `exprs=` argument and passed back as
        positional arguments when the step is applied.

        Returns
        -------
        Steps
            This same `Steps` object, with the new step added at the end, so that calls
            can be chained.
        """
        return self._add(
            "conjointly",
            exprs=exprs,
            pre=pre,
            thresholds=thresholds,
            actions=actions,
            brief=brief,
            active=active,
            dimension=dimension,
        )
