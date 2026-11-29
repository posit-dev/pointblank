from __future__ import annotations

import ast
import copy
import datetime
import decimal
import functools
import hashlib
import inspect
import linecache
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
            f"{name}={_key_text(value, sort_items=name == 'set')}"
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


def _key_text(value: Any, sort_items: bool = False) -> str:
    # The text of a value for a step key. It's the code `to_code()` would write for the value
    # (which is the same in every session), with callables as their source code and tables and
    # other objects (whose text would depend on the data or the session) as their type
    from pointblank.column import Column, ReferenceColumn
    from pointblank.missing import MissingSpec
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
        return "{" + ", ".join(f"{_key_text(k)}: {_key_text(v)}" for k, v in value.items()) + "}"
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
            Thresholds,
            Schema,
            MissingSpec,
            Segment,
        ),
    ):
        return _render_code_value(value)
    if _is_scorer_adapter(value):
        return value._to_code()
    if _is_expression(value):
        return _expression_text(value)
    if callable(value):
        return _callable_text(value)
    return f"<{type(value).__module__}.{type(value).__qualname__}>"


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
    from pointblank.preprocessing import _RowPreservingFunction

    if isinstance(fn, _RowPreservingFunction):
        return f"row_preserving({_callable_text(fn.__wrapped__)})"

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
