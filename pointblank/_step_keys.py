from __future__ import annotations

import ast
import copy
import datetime
import decimal
import functools
import hashlib
import inspect
import linecache
import math
from typing import Any, Union

# The version of the way step keys are computed. It's part of every key (`"<sha1>-<version>"`), so
# that keys computed in different ways are never taken to be of different steps; it must be
# increased whenever a change here (or in how a step's arguments are rendered) changes any key
STEP_KEY_VERSION = 1

# Arguments that don't change what a step checks, so that editing them doesn't break the history
# of the step: how its results are judged and reported, and how it's run
_IGNORED_ARGS = {
    "thresholds",
    "actions",
    "brief",
    "active",
    "dimension",
    "batch_size",
    "max_concurrent",
    "cache",
    "keep_scores",
}

# Arguments whose items can be given in any order without changing what a step checks, so that
# their items are sorted for the key (the order of `order_by=`, by contrast, does matter)
_UNORDERED_ARGS = {"set", "columns_subset", "keys", "columns", "measures", "runs", "types"}

# The version of the way measure keys are computed (see `_measure_key()`), which is part of every
# measure key as it is of every step key
MEASURE_KEY_VERSION = 1

# The methods (other than the aggregate methods, like `col_sum_gt()`) whose steps measure a value
# of the table, and the name of the measure
_MEASURES = {
    "row_count_match": "row_count",
    "col_count_match": "col_count",
    "col_pct_null": "pct_null",
}

# The arguments of a step that are part of its measure key: the measure is of the same column, in
# the same table (after `pre=`), and in the same segment
_MEASURE_ARGS = {"columns", "pre", "segments"}

_FunctionNode = Union[ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef]

# Parts of the printed form of an expression that show it doesn't describe the whole expression:
# Polars shortens long lists (`[0, 1, … 999]`), prints a Series as `Series`, and a Python function
# as `python_udf()`; Narwhals prints a function's memory address (which differs between sessions)
# and, before version 2.10, prints only the expression's metadata
_INCOMPLETE_EXPR_TEXT = ("…", "Series", "python_udf", " at 0x", "Narwhals Expr\n")


class _NoStepKey(Exception):
    # Raised when a value of a step can't be described well enough for a key: such a step gets no
    # key rather than one that could be the same as that of another step
    pass


def _step_key(step: Any) -> str | None:
    """
    Get the key of a step (a `_ValidationInfo` object), which identifies it across runs.

    The key is a hash of what the step checks: its method, columns, values, `na_pass=`, `pre=`,
    and segment, as the step was interrogated (a step with a column selector or `segments=` is
    expanded into steps with one column and one segment each, and every one of them has its own
    key). The thresholds, actions, brief, and other arguments that don't change the check are left
    out. `None` is returned if the key can't be computed, or if a value of the step can't be
    described in full (e.g., a Narwhals expression with a Python function in it), since a key
    shared with another step would wrongly join their histories.
    """
    from pointblank.validate import _validation_info_to_step

    try:
        step_args = _validation_info_to_step(
            step,
            global_thresholds=None,
            global_actions=None,
            warnings_out=[],
            as_interrogated=True,
        )
        if step_args is None:  # pragma: no cover
            method = str(step.assertion_type)
            args = {
                "column": step.column,
                "values": step.values,
                "na_pass": step.na_pass,
                "pre": step.pre,
                "segments": step.segments,
            }
        else:
            method, args = step_args

        # The arguments are sorted by name, so that the order they're listed in doesn't matter
        rendered = ", ".join(
            f"{name}={_key_text(value, sort_items=name in _UNORDERED_ARGS)}"
            for name, value in sorted(args.items())
            if name not in _IGNORED_ARGS
        )
    except Exception:
        # A value that can't be described in full (`_NoStepKey`), or anything unexpected
        return None

    digest = hashlib.sha1(f"{method}({rendered})".encode("utf-8")).hexdigest()
    return f"{digest}-{STEP_KEY_VERSION}"


def _is_current_step_key(key: str | None) -> bool:
    """Check whether a step key was computed by this version of the key computation."""
    return isinstance(key, str) and key.rpartition("-")[2] == str(STEP_KEY_VERSION)


def _measure_name(assertion_type: str | None) -> str | None:
    """
    Get the name of what a step of a method measures in the table (e.g., `"row_count"` for
    `row_count_match()`, `"sum"` for `col_sum_gt()`), or `None` for a method that measures nothing.
    """
    from pointblank._agg import is_valid_agg, split_agg_name

    if assertion_type is None:
        return None
    if assertion_type in _MEASURES:
        return _MEASURES[assertion_type]
    if is_valid_agg(assertion_type):
        return split_agg_name(assertion_type)[0]
    return None


def _measure_key(step: Any) -> str | None:
    """
    Get the key of what a step (a `_ValidationInfo` object) measures, which identifies the measure
    across runs.

    The key is a hash of the measure (e.g., the row count, or the sum of a column), the column, and
    the step's `pre=` and segment. Unlike the step key, it leaves out the value the measure is
    compared with, the tolerance, and the comparison, so that the steps `col_sum_eq(columns="a",
    value=10)` and `col_sum_ge(columns="a", value=5, tol=0.1)` share the history of the sum of
    `a`. `None` is returned for a step that measures nothing, or if the key can't be computed.
    """
    from pointblank.validate import _validation_info_to_step

    measure = _measure_name(step.assertion_type)
    if measure is None:
        return None

    try:
        step_args = _validation_info_to_step(
            step,
            global_thresholds=None,
            global_actions=None,
            warnings_out=[],
            as_interrogated=True,
        )
        if step_args is None:  # pragma: no cover
            return None
        rendered = ", ".join(
            f"{name}={_key_text(value)}"
            for name, value in sorted(step_args[1].items())
            if name in _MEASURE_ARGS
        )
    except Exception:
        return None

    digest = hashlib.sha1(f"{measure}({rendered})".encode("utf-8")).hexdigest()
    return f"{digest}-{MEASURE_KEY_VERSION}"


def _is_current_measure_key(key: str | None) -> bool:
    """Check whether a measure key was computed by this version of the key computation."""
    return isinstance(key, str) and key.rpartition("-")[2] == str(MEASURE_KEY_VERSION)


def _step_measure(step: Any) -> int | float | None:
    """
    Get the value that an interrogated step (a `_ValidationInfo` object) measured in the table:
    the row or column count, the fraction of nulls in the column, or the sum, mean, or standard
    deviation of the column. `None` is returned for a step that measures nothing, or that wasn't
    evaluated, or whose measure isn't a finite number.
    """
    measure = _measure_name(step.assertion_type)
    info = step.val_info
    if measure is None or step.eval_error or not isinstance(info, dict):
        return None

    if measure == "pct_null":
        n_null, total_rows = info.get("n_null"), info.get("total_rows")
        if not isinstance(n_null, int) or not isinstance(total_rows, int) or total_rows == 0:
            return None
        return n_null / total_rows

    value = info.get("actual")
    if isinstance(value, bool) or value is None:
        return None
    if measure in ("row_count", "col_count"):
        return int(value)
    try:
        value = float(value)
    except (TypeError, ValueError):  # pragma: no cover
        return None
    return value if math.isfinite(value) else None


def _key_text(value: Any, sort_items: bool = False) -> str:
    # The text of a value for a step key. It's the code `to_code()` would write for the value
    # (which is the same in every session), with callables as their source code and tables and
    # other objects (whose text would depend on the data or the session) as their type
    from pointblank._baseline import Anomaly, Baseline
    from pointblank._geo_region import Region
    from pointblank._nested import ListColumn
    from pointblank.column import Column, ReferenceColumn
    from pointblank.missing import MissingSpec, _missing_spec_to_code
    from pointblank.schema import Schema
    from pointblank.segments import Segment
    from pointblank.thresholds import Thresholds
    from pointblank.validate import _as_python_scalar, _is_scorer_adapter, _render_code_value

    value = _as_python_scalar(value)

    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_key_text(item) for item in value]
        # The values of a set have no order (and a Python set's order can differ between sessions)
        if sort_items or isinstance(value, (set, frozenset)):
            items.sort()
        text = ", ".join(items)
        return f"({text})" if isinstance(value, tuple) else f"[{text}]"
    if isinstance(value, dict):
        # The items of a dictionary (e.g., the `tolerance=` of `tbl_match()`) have no order that
        # matters, so they're sorted by key
        items = sorted(f"{_key_text(k)}: {_key_text(v)}" for k, v in value.items())
        return "{" + ", ".join(items) + "}"
    if isinstance(value, MissingSpec):
        return _missing_spec_to_code(value, for_step_key=True)
    if value is None or isinstance(
        value,
        (
            bool,
            int,
            float,
            str,
            datetime.date,
            datetime.time,
            datetime.timedelta,
            decimal.Decimal,
            Column,
            ReferenceColumn,
            Baseline,
            Anomaly,
            Thresholds,
            Schema,
            Segment,
            ListColumn,
        ),
    ):
        return _render_code_value(value)
    if _is_scorer_adapter(value):
        return value._to_code()
    if _is_expression(value):
        return _expression_text(value)
    if callable(value):
        return _callable_text(value)
    if isinstance(value, Region):
        return _region_text(value)
    return f"<{type(value).__module__}.{type(value).__qualname__}>"


def _region_text(region: Any) -> str:
    # The text of the region of a `col_vals_geo_in_region()` step: the country codes, the bounding
    # box, or the region as `to_code()` writes it (a shapely geometry as WKT); a table of polygons,
    # like other tables, is described by its type (and name)
    from pointblank.validate import _region_literal

    if region.kind == "country":
        # (a list of one country is the country, and the order of the countries doesn't matter)
        codes = region.code if region.code is not None else sorted(region.codes)
        return f"region:{_key_text(codes)}"
    if region.kind == "bbox":
        return f"region:{_key_text(region.bbox_literal)}"
    if region.kind == "by_row" and region.ref_column is not None:
        # (the column of keys, and the table of polygons with its column of keys)
        table = f"<region table {region.table_name or ''}>"
        return f"region:{_key_text(_region_literal(region))} in {table}.{region.ref_column}"
    literal = _region_literal(region)
    if literal is None:
        return f"<region table {region.table_name or ''}>"
    return f"region:{_key_text(literal)}"


def _is_expression(value: Any) -> bool:
    # A Polars, Narwhals, or PySpark expression, whose text usually describes it (e.g.,
    # `[(col("a")) > (dyn int: 0)]`; see `_expression_text()`); the text of an Ibis expression has
    # the names of its tables, which can differ between sessions
    module = type(value).__module__.split(".")[0]
    name = type(value).__name__
    return (module in ("polars", "narwhals") and name == "Expr") or (
        module == "pyspark" and name == "Column"
    )


def _expression_text(expr: Any) -> str:
    # The text of an expression for a step key: its printed form if that describes the whole
    # expression, or else (for a Polars expression) its serialized form, which holds every value
    text = str(expr)
    if not any(part in text for part in _INCOMPLETE_EXPR_TEXT):
        return f"expr:{text}"

    if type(expr).__module__.split(".")[0] == "polars":
        try:
            return f"expr-json:{expr.meta.serialize(format='json')}"
        except Exception:  # pragma: no cover
            pass

    raise _NoStepKey


def _callable_text(fn: Any) -> str:
    # The text of a callable for a step key: its source code if it can be found, so that the key
    # is the same in every session (and changes when the function is edited)
    from pointblank.preprocessing import _RowPreservingFunction, _SqlFilter

    if isinstance(fn, _RowPreservingFunction):
        return f"row_preserving({_callable_text(fn.__wrapped__)})"
    if isinstance(fn, _SqlFilter):
        return fn._to_code()

    if isinstance(fn, functools.partial):
        args = [_key_text(arg) for arg in fn.args]
        args += [f"{name}={_key_text(arg)}" for name, arg in sorted(fn.keywords.items())]
        return f"partial({', '.join([_callable_text(fn.func), *args])})"

    code = getattr(fn, "__code__", None)
    if code is None:
        # A built-in function, a class, or a callable object
        target = fn if inspect.isroutine(fn) or inspect.isclass(fn) else type(fn)
        return f"{getattr(target, '__module__', '')}.{getattr(target, '__qualname__', '')}"

    source = _function_source(fn, code)
    if source is not None:
        return source

    # Without the source (e.g., for a function defined in the Python REPL), the function's
    # bytecode is used; it's the same in every session, but not on other versions of Python
    return f"bytecode:{_code_fingerprint(code)}"


def _function_source(fn: Any, code: Any) -> str | None:
    # The source code of a function or lambda, in a standard form (the code as Python would print
    # it, without comments, decorators, or the original layout), or `None` if it can't be found
    # with certainty
    from pointblank._utils import _parse_source

    # A function made from Python code in YAML holds the code (see `_eval_python_code()`)
    source = getattr(fn, "_pb_source", None)
    if source is None:
        linecache.checkcache(code.co_filename)
        source = "".join(linecache.getlines(code.co_filename, getattr(fn, "__globals__", None)))
    if not source:
        return None

    try:
        tree = _parse_source(source)
    except (SyntaxError, ValueError):  # pragma: no cover
        return None

    is_lambda = code.co_name == "<lambda>"
    candidates: list[_FunctionNode] = []
    for node in ast.walk(tree):
        if is_lambda and isinstance(node, ast.Lambda):
            first_line = node.lineno
        elif (
            not is_lambda
            and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == code.co_name
        ):
            # The first line of a decorated function's code is that of its first decorator
            first_line = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        else:
            continue
        if first_line == code.co_firstlineno:
            candidates.append(node)

    if len(candidates) > 1:
        # Several lambdas start on the line: the right one holds the positions of the code's
        # instructions (and is the innermost one that does, for a lambda inside another)
        candidates = [node for node in candidates if _node_holds_code(node, code)]
        candidates.sort(key=lambda node: (node.lineno, node.col_offset), reverse=True)
        candidates = candidates[:1]

    if len(candidates) != 1:
        return None

    node = candidates[0]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        # `@row_preserving` is already in the text of the function (as with `row_preserving(fn)`)
        node = copy.copy(node)
        node.decorator_list = []

    return ast.unparse(node)


def _node_holds_code(node: _FunctionNode, code: Any) -> bool:
    # Whether all the instructions of a code object are within the source span of an AST node (the
    # positions of instructions are known on Python 3.11 and later)
    if not hasattr(code, "co_positions"):  # pragma: no cover
        return False

    start = (node.lineno, node.col_offset)
    end = (node.end_lineno, node.end_col_offset)
    positions = [
        (line, col, end_line, end_col)
        for line, end_line, col, end_col in code.co_positions()
        if None not in (line, end_line, col, end_col) and (line, col) != (end_line, end_col)
    ]
    return bool(positions) and all(
        start <= (line, col) and (end_line, end_col) <= end
        for line, col, end_line, end_col in positions
    )


def _code_fingerprint(code: Any) -> str:
    # A hash of a code object's bytecode, names, and constants (with any code objects among the
    # constants, such as those of nested functions, hashed in the same way)
    consts = [
        _code_fingerprint(const) if inspect.iscode(const) else repr(const)
        for const in code.co_consts
    ]
    parts = [code.co_code.hex(), repr(code.co_names), repr(code.co_varnames), repr(consts)]
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()
